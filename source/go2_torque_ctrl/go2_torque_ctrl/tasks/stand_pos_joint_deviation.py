"""Position-PD standing with a single joint-angle tracking penalty."""

import gymnasium as gym
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .agents.rsl_rl_ppo_cfg import (
    StandPosJointDeviation200RunnerCfg as StandPosJointDeviation200RunnerCfg,
)
from .config import StandPos200EnvCfg


TASK_ID = "Isaac-Go2-V56-StandPosJointDeviation200-v0"


def joint_deviation_mse(env):
    robot = env.scene["robot"]
    return (robot.data.joint_pos - robot.data.default_joint_pos).square().mean(dim=1)


@configclass
class JointDeviationRewardsCfg:
    joint_deviation = RewardTermCfg(func=joint_deviation_mse, weight=-1.0)


@configclass
class StandPosJointDeviation200EnvCfg(StandPos200EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards = JointDeviationRewardsCfg()
        # Start near floor contact, with the unmodified V56 standing joint angles.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.325)
        self.events.reset_base.params = {"pose_range": {}, "velocity_range": {}}
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None


gym.register(
    id=TASK_ID,
    entry_point="go2_torque_ctrl.tasks.metrics:StandForceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:StandPosJointDeviation200EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__package__}.agents.rsl_rl_ppo_cfg:StandPosJointDeviation200RunnerCfg",
    },
)
