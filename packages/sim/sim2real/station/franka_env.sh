# Make the locally built franka_msgs (packages/deploy/ros_msgs/install) visible to ros2 / rosbag2 / extract.py.
# colcon's own setup script does not add it in the pixi envs (it leaves AMENT_PREFIX_PATH unchanged), so a bag
# recorded without this silently drops /paco/franka_robot_state_broadcaster/robot_state ("unknown type").
# Use from ~/imitate_aria/packages/deploy, inside the pixi env:
#   pixi run --as-is -e pose bash -c "source $S2R/station/franka_env.sh && ros2 bag record ..."
_f="$(pwd)/ros_msgs/install/franka_msgs"
if [ ! -d "$_f" ]; then
    echo "franka_env.sh: $_f not found (run from packages/deploy; build it with: pixi run -e station build-msgs)" >&2
else
    export AMENT_PREFIX_PATH="$_f:${AMENT_PREFIX_PATH}"
    export LD_LIBRARY_PATH="$_f/lib:${LD_LIBRARY_PATH}"
fi
unset _f
