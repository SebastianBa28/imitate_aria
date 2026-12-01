"""Luxonis OAK-D Pro through depthai 2.x, in the same mode as the in-scene recorder (record_cams.py on the
in-scene branch), except that the colour is scaled on the camera to `width` x `height` instead of 1920x1080.

Colour: the 1080p sensor scaled by one factor (full field of view), autofocus locked at the calibrated lens
position so the intrinsics hold. Depth: the 640x400 mono pair, aligned to the colour on the camera at the
colour size. Colour and depth are paired by capture time on the camera. No ROS here (oak_node wraps it).
"""
from datetime import timedelta
from fractions import Fraction

SENSOR_W, SENSOR_H = 1920, 1080


def assign(names, pinned, connected):
    """{name: MxId}. pinned: {name: MxId or None}. connected: MxIds of the connected OAKs.
    Pinned names take their unit; the others take the remaining units in MxId order (the recorder's rule,
    so a name means the same unit as in the calibration as long as the same cameras are plugged in)."""
    connected = sorted(connected)
    out, missing = {}, []
    for name in names:
        mxid = (pinned or {}).get(name)
        if mxid:
            if mxid not in connected:
                missing.append(f"{name} (MxId {mxid})")
            out[name] = mxid
    free = [m for m in connected if m not in out.values()]
    for name in names:
        if name not in out:
            if free:
                out[name] = free.pop(0)
            else:
                missing.append(name)
    if missing:
        raise RuntimeError(f"OAK camera not found for {', '.join(missing)}: connected MxIds {connected or 'none'}. "
                           "Is every camera plugged in (USB 3), and not open in another program?")
    return out


def check_size(width, height):
    scale = Fraction(width, SENSOR_W)
    if Fraction(height, SENSOR_H) != scale or scale > 1:
        raise ValueError(f"cameras.width/height {width}x{height} must be 1920x1080 scaled down by one factor "
                         "(e.g. 960x540)")
    return scale


class OakCamera:
    """One opened OAK. queue.tryGet() returns a group with "rgb" (BGR ImgFrame) and "depth" (uint16 mm)."""

    def __init__(self, mxid, width, height, fps, ir_projector_ma=0):
        import depthai as dai

        scale = check_size(width, height)
        # depthai 2.32 needs a DeviceInfo from a device search, not one built from the MxId
        info = next((d for d in dai.Device.getAllAvailableDevices() if d.getMxId() == mxid), None)
        if info is None:
            raise RuntimeError(f"OAK {mxid} not found (unplugged, or open in another program?)")
        self.device = dai.Device(info, maxUsbSpeed=dai.UsbSpeed.SUPER)
        self.mxid, self.width, self.height = mxid, width, height
        self.usb = str(self.device.getUsbSpeed()).rsplit(".", 1)[-1]
        calib = self.device.readCalibration()
        a = dai.CameraBoardSocket.CAM_A
        self.lens = calib.getLensPosition(a)

        p = dai.Pipeline()
        rgb = p.create(dai.node.ColorCamera)
        rgb.setBoardSocket(a)
        rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        rgb.setIspScale(scale.numerator, scale.denominator)
        rgb.setFps(fps)
        if self.lens:   # autofocus would change the intrinsics: hold the lens where it was calibrated
            rgb.initialControl.setManualFocus(self.lens)
        monos = []
        for sock in (dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C):
            m = p.create(dai.node.MonoCamera)
            m.setBoardSocket(sock)
            m.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
            m.setFps(fps)
            monos.append(m)
        st = p.create(dai.node.StereoDepth)
        st.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
        st.initialConfig.setMedianFilter(dai.StereoDepthProperties.MedianFilter.KERNEL_7x7)
        st.setLeftRightCheck(True)       # fewer wrong depths at occlusion edges (fingers)
        st.setExtendedDisparity(False)   # True halves the min depth (~35 -> ~20 cm) but costs fps and the median filter
        st.setSubpixel(True)
        st.setDepthAlign(a)
        st.setOutputSize(width, height)  # aligning at full 1080p on the camera caps it at ~26 fps
        monos[0].out.link(st.left)
        monos[1].out.link(st.right)
        sync = p.create(dai.node.Sync)   # pairs colour and depth by capture time on the camera
        sync.setSyncThreshold(timedelta(milliseconds=17))
        rgb.isp.link(sync.inputs["rgb"])
        st.depth.link(sync.inputs["depth"])
        xout = p.create(dai.node.XLinkOut)
        xout.setStreamName("sync")
        sync.out.link(xout.input)
        self.device.startPipeline(p)
        if ir_projector_ma:
            self.device.setIrLaserDotProjectorBrightness(float(ir_projector_ma))
        self.queue = self.device.getOutputQueue("sync", maxSize=4, blocking=False)

        self.K = calib.getCameraIntrinsics(a, width, height)              # 3x3 nested list
        self.coeffs = list(calib.getDistortionCoefficients(a))[:8]          # k1 k2 p1 p2 k3 k4 k5 k6
        self.product = calib.getEepromData().productName or "OAK"

    def close(self):
        self.device.close()


def connected_mxids():
    import depthai as dai
    return [d.getMxId() for d in dai.Device.getAllAvailableDevices()]
