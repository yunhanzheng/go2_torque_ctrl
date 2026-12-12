"""Train a direct torque controller to hold the default Go2 standing pose."""

import gymnasium as gym
from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg

from .agents.rsl_rl_ppo_cfg import (
    RUN_NAME as RUN_NAME,
    StandTorqueHoldRunnerCfg as StandTorqueHoldRunnerCfg,
)
from .config import StandTorque200EnvCfg


TASK_ID = "Isaac-Go2-V56-StandTorqueHold200-v0"


@configclass
class StandTorqueHoldEnvCfg(StandTorque200EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        rough = UnitreeGo2RoughEnvCfg()
        self.observations.policy = rough.observations.policy
        self.scene.height_scanner = rough.scene.height_scanner
        self.scene.height_scanner.update_period = self.sim.dt
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.325)
        self.events.reset_base.params = {"pose_range": {}, "velocity_range": {}}
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
        for name in ("add_base_mass", "base_com", "base_external_force_torque", "push_robot"):
            setattr(self.events, name, None)
        self.rewards.track_lin_vel_xy_exp.weight = 0.2
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.08
        self.rewards.track_ang_vel_z_exp.weight = 0.0
        self.rewards.base_height_l2 = RewardTermCfg(
            func=mdp.base_height_l2, weight=-35.0, params={"target_height": 0.30}
        )
        self.rewards.joint_deviation_l1 = RewardTermCfg(func=mdp.joint_deviation_l1, weight=-0.1)
        self.rewards.joint_vel_l2 = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.0125)
        self.terminations.low_base_height = TerminationTermCfg(
            func=mdp.root_height_below_minimum, params={"minimum_height": 0.18}
        )


gym.register(
    id=TASK_ID,
    entry_point="go2_torque_ctrl.tasks.metrics:StandForceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:StandTorqueHoldEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__package__}.agents.rsl_rl_ppo_cfg:StandTorqueHoldRunnerCfg",
    },
)
