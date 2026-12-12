"""The stock Isaac Lab Go2 Flat task with joint effort actions."""

import gymnasium as gym

from isaaclab.envs.mdp import JointEffortActionCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2 import agents
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import (
    UnitreeGo2FlatEnvCfg,
)


TASK_ID = "Isaac-Velocity-Flat-Unitree-Go2-Torque-v0"


@configclass
class UnitreeGo2FlatTorqueEnvCfg(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        position_action = self.actions.joint_pos
        self.actions.joint_pos = JointEffortActionCfg(
            asset_name=position_action.asset_name,
            joint_names=position_action.joint_names,
            scale=1.0,  # N.m per unit of policy output
        )
        legs = self.scene.robot.actuators["base_legs"]
        legs.stiffness = 0.0
        legs.damping = 0.0


gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:UnitreeGo2FlatTorqueEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatPPORunnerCfg",
    },
)
