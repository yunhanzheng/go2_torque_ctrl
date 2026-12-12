# Go2 Torque Control

An Isaac Lab extension for Unitree Go2 standing and flat walking with direct joint torque control.

## Repository layout

- [Task definitions](source/go2_torque_ctrl/go2_torque_ctrl/tasks) register the environments and define their observations, rewards, and actions.
- [PPO configurations](source/go2_torque_ctrl/go2_torque_ctrl/tasks/agents/rsl_rl_ppo_cfg.py) define the policy networks and training settings.
- [Shared utilities](source/go2_torque_ctrl/go2_torque_ctrl/utils) support policy evaluation, standing references, and PD analysis.
- [RSL-RL entry points](scripts/rsl_rl) run training and playback. [Diagnostics](scripts/tools) inspect simulation and evaluation results.
- [Extension metadata](source/go2_torque_ctrl/config/extension.toml) describes the installable Isaac Lab extension.

Local training data and artifacts live in `logs/rsl_rl/`, `outputs/`, and `recordings/`. Git ignores these directories.

## Install and list tasks

Use the official Isaac Lab checkout that matches the installed Isaac Sim. The current local setup
uses the upstream `v2.3.2` tag with Isaac Sim 5.1 and Python 3.11. The Go2 standing and flat-walking
tasks remain an editable extension in this repository; they are registered alongside Isaac Lab's
built-in Go2 flat and rough tasks.

```bash
ISAACLAB_ROOT=/path/to/IsaacLab-2.3.2
source /path/to/isaaclab232/bin/activate  # Isaac Lab / Isaac Sim Python environment
"$ISAACLAB_ROOT/isaaclab.sh" -p -m pip install -e source/go2_torque_ctrl
"$ISAACLAB_ROOT/isaaclab.sh" -p scripts/list_envs.py
```

| Task ID | Purpose |
| --- | --- |
| `Isaac-Go2-V56-StandTorqueHold200-v0` | Standing from the default Go2 pose with direct torque control. The runner defaults to 1000 iterations. |
| `Isaac-Go2-V56-WalkFlatTorque200-v0` | Flat walking with the official Go2 Flat rewards and velocity commands, direct torque control, and the Go2 Rough height scan for the standing checkpoint's 235-dimensional input. |
| `Isaac-Go2-V56-WalkRoughTorque200-v0` | Official Go2 Rough environment and rewards with direct torque control; warm-start from a flat-walking checkpoint. |
| `Isaac-Velocity-Flat-Unitree-Go2-Torque-v0` | Official Go2 Flat environment with effort actions. |

The upstream configurations are installed with `isaaclab_tasks`. They reside under `isaaclab_tasks.manager_based.locomotion.velocity.config.go2`.

## Train flat walking from the standing checkpoint

Use the selected `stand_torque.pt` from an existing local or BayesDL copy of this project. It lives at `outputs/stand_torque/stand_torque.pt` and is not included in a fresh Git clone. Copy it to that path before running the command.

```bash
"$ISAACLAB_ROOT/isaaclab.sh" -p scripts/rsl_rl/train.py \
  --headless \
  --task Isaac-Go2-V56-WalkFlatTorque200-v0 \
  --num_envs 4096 \
  --max_iterations 10000 \
  --init_actor outputs/stand_torque/stand_torque.pt \
  --logger tensorboard \
  --run_name walk_flat_from_stand
```

The actor starts from the standing checkpoint. The loader converts its action standard deviations to `log_std`. The critic and optimizer start fresh, and training logs are written to `logs/rsl_rl/`.

## Fine-tune the torque walking policy on rough terrain

This task uses Isaac Lab's official Go2 rough scene, commands, observations, and reward table,
with direct joint-torque actions. It warm-starts the actor from `outputs/walk_flat/walk_flat.pt`
and starts a fresh critic and optimizer. The runner uses a 3e-4 learning rate and defaults to
2,000 iterations.

```bash
"$ISAACLAB_ROOT/isaaclab.sh" -p scripts/rsl_rl/train.py \
  --headless \
  --task Isaac-Go2-V56-WalkRoughTorque200-v0 \
  --num_envs 4096 \
  --max_iterations 2000 \
  --init_actor outputs/walk_flat/walk_flat.pt \
  --logger tensorboard \
  --run_name walk_rough_from_walk_flat_10000
```
