"""Topic and service names between the robot nodes, the policy and the dashboard.

Arm topics keep the contract of the external Franka controller (as in rwr_system): it subscribes to
ARM_POSE_CMD and publishes ARM_POSE, both geometry_msgs/PoseStamped in frame ARM_FRAME.
"""

# hand (sensor_msgs/JointState, radians, names = hand.JOINT_NAMES)
HAND_STATE = "/right/hand/joint_states"
HAND_COMMAND = "/right/hand/command"
HAND_ESTOP = "/right/hand/estop"            # std_srvs/SetBool, true = release torque and disconnect
HAND_TORQUE = "/right/hand/set_torque"      # std_srvs/SetBool

# arm (geometry_msgs/PoseStamped)
ARM_POSE = "/right/arm/end_effector_pose"
ARM_POSE_CMD = "/right/arm/end_effector_pose_cmd"
ARM_FRAME = "world"
# arm joints (sensor_msgs/JointState, rad), published by the controller's joint_state_broadcaster (~30 Hz).
# Match by name: /paco/franka/joint_states has the same values in another order.
ARM_JOINT_STATE = "/paco/joint_states"
ARM_JOINT_NAMES = tuple(f"right_joint{i}" for i in range(1, 8))

# cameras: two Luxonis OAK-D Pro (deploy/nodes/oak_node.py). Same names as the in-scene recorder and its
# calibration (record_cams.py on the in-scene branch): without a configured MxId, the n-th name is the
# n-th connected OAK in MxId order.
CAMERAS = ("oak", "oak_1")


def camera_color(cam):
    return f"/{cam}/color/image_raw"       # sensor_msgs/Image rgb8


def camera_depth(cam):
    return f"/{cam}/depth/image_raw"       # sensor_msgs/Image 16UC1, mm, aligned to the colour image (0 = no depth)


def camera_info(cam):
    return f"/{cam}/color/camera_info"     # sensor_msgs/CameraInfo (latched), rational_polynomial distortion


# object tracker (deploy/nodes/tracker_node.py): live object points from both cameras, fused, robot base frame
OBJECT_POINTS = "/tracker/object_points"   # sensor_msgs/PointCloud2 in ARM_FRAME: fields x, y, z (float32, NaN =
                                           # not tracked now), obj_id (uint8); fixed slots per object (station.yaml
                                           # vision.n_points); stamp = capture time of the newest frame used
TRACKER_STATE = "/tracker/state"           # std_msgs/String, JSON, latched: idle|initializing|tracking|lost, message
TRACKER_METRICS = "/tracker/metrics"       # std_msgs/String, JSON per update (latency, valid points per object, ...)
TRACKER_COMMAND = "/tracker/command"       # std_msgs/String: init (segment + start tracking) | stop

# policy
POLICY_ACTION_HAND = "/policy/action_hand"         # JointState, published in preview and live
POLICY_ACTION_ARM = "/policy/action_arm"           # PoseStamped, published in preview and live
POLICY_METRICS = "/policy/metrics"                 # std_msgs/String, JSON (see policy_node)
POLICY_STATE = "/policy/state"                     # std_msgs/String, JSON, latched
POLICY_KEYPOINTS = "/policy/keypoints"             # PointCloud2 (ros_util.points_msg, obj_id = keypoint index): the
                                                   # keypoint targets behind the last action, when the policy gives them
POLICY_CHUNK = "/policy/chunk"                     # std_msgs/String, JSON {execute_steps, anchor_steps, crossfade_steps,
                                                   # slowdown}: how a chunked policy plays its plans (palm_track.py);
                                                   # applied while idle, the result shows in POLICY_STATE
POLICY_COMMAND = "/policy/command"                 # std_msgs/String: start|stop|reset|home|live|preview; result shows in POLICY_STATE
