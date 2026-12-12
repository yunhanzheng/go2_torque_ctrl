"""Rough-terrain torque walking fine-tuned from the flat-walking policy."""

import gymnasium as gym

from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import (
    UnitreeGo2RoughEnvCfg,
)

from .actions import DirectTorqueActionCfg
from .agents.rsl_rl_ppo_cfg import WalkRoughRunnerCfg


TASK_ID = "Isaac-Go2-V56-WalkRoughTorque200-v0"


@configclass
class WalkRoughEnvCfg(UnitreeGo2RoughEnvCfg):
    """Official Go2 rough task with the project's direct-torque action and force metrics."""

    action_scale: float = 1.0
    metrics_interval_steps: int = 16
    metrics_warmup_s: float = 0.25

    def __post_init__(self):
        super().__post_init__()

        self.decimation = 1
        self.sim.render_interval = 1
        self.scene.height_scanner.update_period = self.sim.dt

        self.actions.joint_pos = DirectTorqueActionCfg(
            asset_name="robot",
            joint_names=[".*"],
            scale=1.0,
            action_scale=self.action_scale,
            torque_limit=23.5,
        )
        legs = self.scene.robot.actuators["base_legs"]
        legs.stiffness = 0.0
        legs.damping = 0.0

        # The custom environment entry point logs the same foot-force metrics as flat walking.
        self.scene.feet_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            history_length=0,
            track_air_time=False,
            debug_vis=False,
        )


gym.register(
    id=TASK_ID,
    entry_point="go2_torque_ctrl.tasks.metrics:StandForceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:WalkRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__package__}.agents.rsl_rl_ppo_cfg:WalkRoughRunnerCfg",
    },
)
