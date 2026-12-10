"""Flat forward walking with stock Isaac Lab rewards and direct torque control."""

import gymnasium as gym
from copy import deepcopy

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import (
    UnitreeGo2FlatEnvCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
    UnitreeGo2RoughEnvCfg,
)

from .agents.rsl_rl_ppo_cfg import (
    WalkFlatRunnerCfg as WalkFlatRunnerCfg,
)
from .stand_torque_hold import StandTorqueHoldEnvCfg


TASK_ID = "Isaac-Go2-V56-WalkFlatTorque200-v0"


@configclass
class WalkFlatEnvCfg(StandTorqueHoldEnvCfg):
    metrics_interval_steps: int = 8

    def __post_init__(self):
        super().__post_init__()
        flat = UnitreeGo2FlatEnvCfg()
        rough = UnitreeGo2RoughEnvCfg()
        self.commands = flat.commands
        self.rewards = flat.rewards
        # Keep the 187-ray height scan used by stand_torque.pt (235-D actor input),
        # while the scene itself remains the stock flat plane.
        self.scene.height_scanner = deepcopy(rough.scene.height_scanner)
        self.observations.policy.height_scan = deepcopy(rough.observations.policy.height_scan)


gym.register(
    id=TASK_ID,
    entry_point="go2_torque_ctrl.tasks.metrics:StandForceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:WalkFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__package__}.agents.rsl_rl_ppo_cfg:WalkFlatRunnerCfg",
    },
)
