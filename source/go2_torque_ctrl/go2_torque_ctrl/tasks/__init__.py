"""Go2 torque-control task registrations and manager-based configs."""

# Importing the extension task package registers its Gymnasium task IDs.
from . import config, go2_flat_torque, stand_pos_joint_deviation, stand_torque_hold, walk_flat, walk_rough  # noqa: F401
