"""RSL-RL PPO settings for the Go2 torque extension."""

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2RoughPPORunnerCfg,
)

# Preserve 0.48 seconds per rollout at 200 Hz.
PHYSICS_RATE_STEPS = 96
RUN_NAME = "stand_torque"


@configclass
class StandPosRunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """Stock flat PPO runner, only renamed so the two arms land in separate folders.

    ``max_iterations`` (300), ``save_interval`` (50), the network, the optimiser and the PPO
    hyper-parameters are left at the values IsaacLab ships, and both arms inherit the same
    ones.  ``train.py --max_iterations`` raises the budget from the command line for a longer
    run; the config itself never hands one arm more iterations than the other.
    """

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v56_stand_pos"


@configclass
class StandTorqueRunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """Identical runner to :class:`StandPosRunnerCfg` - the algorithm is not a variable here."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v56_stand_torque"
        self.max_iterations = 1000


@configclass
class StandPos200RunnerCfg(StandPosRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = PHYSICS_RATE_STEPS
        self.experiment_name = "v56_stand_pos200"


@configclass
class StandTorque200RunnerCfg(StandTorqueRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = PHYSICS_RATE_STEPS
        self.experiment_name = "v56_stand_torque200"


@configclass
class StandTorqueHoldRunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = RUN_NAME
        self.max_iterations = 1000
        rough_policy = WalkRoughRunnerCfg().policy
        self.policy.actor_hidden_dims = rough_policy.actor_hidden_dims
        self.policy.critic_hidden_dims = rough_policy.critic_hidden_dims
        self.policy.activation = rough_policy.activation
        self.policy.noise_std_type = "scalar"


@configclass
class StandPosJointDeviation200RunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v56_stand_pos_joint_deviation200"


@configclass
class WalkFlatRunnerCfg(StandTorqueHoldRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v56_walk_flat_torque200_isaaclab_default_rewards"
        self.max_iterations = 2000
        self.num_steps_per_env = 96
        self.algorithm.learning_rate = 3e-4
        # Match the stand_torque.pt actor/critic architecture (235 -> 512 -> 256 -> 128).
        self.policy.noise_std_type = "scalar"
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]


@configclass
class WalkRoughRunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    """Rough fine-tuning runner, initialized from the flat-walking actor."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "v56_walk_rough_torque200_from_walk_flat"
        self.max_iterations = 2000
        self.num_steps_per_env = PHYSICS_RATE_STEPS
        self.algorithm.learning_rate = 3e-4
        # Match the effective actuator clamp (23.5 Nm / 1 Nm per action unit).
        self.clip_actions = 23.5
        self.policy.noise_std_type = "scalar"
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]
