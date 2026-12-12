"""Train a Go2 torque-control task with Isaac Lab's PPO runner.

Four tasks are registered, in two matched pairs: the two arms at the official 50 Hz policy rate
(``stand_pos`` / ``stand_torque``) and the same two at the physics rate (``stand_pos200`` /
``stand_torque200``), which is the only way to give both controllers the same loop bandwidth - see
the module docstring of ``config.py``.

The runner is IsaacLab's stock ``UnitreeGo2FlatPPORunnerCfg`` (network, optimiser, PPO
hyper-parameters); only the experiment name differs, plus the ``num_steps_per_env`` correction
that keeps an iteration at 0.48 s of physical time when the control rate quadruples.  Force
metrics reach wandb/TensorBoard through ``extras["log"]``, see ``metrics.py``.
"""
from __future__ import annotations

import argparse
import os
import sys

# --- Path bootstrap so this entry point works from any current directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
_PACKAGE_ROOT = os.path.join(_REPO_ROOT, "source", "go2_torque_ctrl")
_RSL_RL_SCRIPTS = os.path.join(_REPO_ROOT, "scripts", "rsl_rl")
for _p in (_PACKAGE_ROOT, _REPO_ROOT, _RSL_RL_SCRIPTS, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Train a V56 standing agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of a recorded video (steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-Go2-V56-StandTorque-v0",
    help=(
        "Task id: Isaac-Go2-V56-StandPos-v0 / -StandTorque-v0 (official 50 Hz) and"
        " -StandPos200-v0 / -StandTorque200-v0 (bandwidth-matched pair at 200 Hz),"
        " -StandPosJointDeviation200-v0 (position PD with a joint-angle objective), and"
        " -WalkFlatTorque200-v0 (flat walking with stock rewards)."
        " Isaac-Velocity-Flat-Unitree-Go2-Torque-v0 uses stock Go2 Flat settings with effort actions."
    ),
)
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL policy training iterations.")
parser.add_argument(
    "--init_actor", type=str, default=None,
    help="Initialize only the actor weights from an RSL-RL checkpoint; critic and optimizer start fresh.",
)
parser.add_argument(
    "--reset_actor_std", action="store_true",
    help="Set the warm-started actor's initial action standard deviation to 1.",
)
parser.add_argument(
    "--action_scale",
    type=float,
    default=None,
    help="Override the torque variant's N.m per unit of network output (ignored by the position task).",
)
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib.metadata as metadata
import logging
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

# Registers the four V56 tasks (two official-rate arms, two at the physics rate).
import go2_torque_ctrl.tasks.config  # noqa: F401
from go2_torque_ctrl.tasks.go2_flat_torque import TASK_ID as GO2_FLAT_TORQUE_TASK_ID
from go2_torque_ctrl.tasks.stand_torque_hold import TASK_ID as STAND_TORQUE_HOLD_TASK_ID
from go2_torque_ctrl.tasks.stand_pos_joint_deviation import TASK_ID as STAND_POS_JOINT_DEVIATION_TASK_ID
from go2_torque_ctrl.tasks.walk_flat import TASK_ID as WALK_FLAT_TASK_ID
from go2_torque_ctrl.tasks.walk_rough import TASK_ID as WALK_ROUGH_TASK_ID
from go2_torque_ctrl.utils.rsl_rl_compat import load_actor_checkpoint, normalize_runner_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

logger = logging.getLogger(__name__)

RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    raise RuntimeError(
        f"Please install rsl-rl-lib >= {RSL_RL_VERSION}. Existing version is: '{installed_version}'"
    )

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # Torque-scale calibration hook.  The position task has no such field, so the flag is
    # ignored there on purpose instead of failing.
    if args_cli.action_scale is not None:
        if hasattr(env_cfg, "action_scale"):
            env_cfg.action_scale = args_cli.action_scale
            env_cfg.actions.joint_pos.action_scale = args_cli.action_scale
            print(f"[INFO] action_scale -> {args_cli.action_scale} N.m per unit output", flush=True)
        else:
            print("[INFO] --action_scale ignored: position-control task", flush=True)

    agent_cfg = normalize_runner_cfg(agent_cfg, installed_version)

    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    if agent_cfg.resume and args_cli.init_actor:
        raise ValueError("Choose either --resume or --init_actor.")
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if agent_cfg.class_name != "OnPolicyRunner":
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    if getattr(agent_cfg, "check_for_nan", False):
        def _check_finite(value, label):
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise FloatingPointError(f"Non-finite values in {label}.")
            if hasattr(value, "items"):
                for key, item in value.items():
                    _check_finite(item, f"{label}.{key}")

        def _check_actor_state(module, inputs, kwargs):
            _check_finite(inputs[0], "actor observations")
            for name in ("std", "log_std"):
                if hasattr(module, name):
                    _check_finite(getattr(module, name), f"actor {name}")

        _actor_model = getattr(runner.alg, "actor", None)
        if _actor_model is None:
            _actor_model = runner.alg.policy.actor
        _actor_model.register_forward_pre_hook(_check_actor_state, with_kwargs=True)
        _process_env_step = runner.alg.process_env_step

        def _checked_process_env_step(observations, rewards, dones, extras):
            _check_finite(observations, "environment observations")
            if isinstance(rewards, torch.Tensor) and not torch.isfinite(rewards).all():
                reward_manager = env.unwrapped.reward_manager
                print("[ERROR] Non-finite reward terms:", flush=True)
                for index, name in enumerate(reward_manager._term_names):
                    term = reward_manager._step_reward[:, index]
                    if not torch.isfinite(term).all():
                        finite = term[torch.isfinite(term)]
                        finite_range = (
                            (finite.min().item(), finite.max().item()) if finite.numel() else "none"
                        )
                        print(
                            f"  {name}: nonfinite={int((~torch.isfinite(term)).sum().item())}/"
                            f"{term.numel()} finite_range={finite_range}",
                            flush=True,
                        )
                        if name == "action_rate_l2":
                            action_manager = env.unwrapped.action_manager
                            action = action_manager.action
                            previous_action = action_manager.prev_action
                            bad_ids = torch.nonzero(~torch.isfinite(term), as_tuple=False).flatten()
                            for env_id in bad_ids[:8].tolist():
                                print(
                                    f"    env={env_id} action={action[env_id].detach().cpu().tolist()} "
                                    f"prev_action={previous_action[env_id].detach().cpu().tolist()}",
                                    flush=True,
                                )
            _check_finite(rewards, "environment rewards")
            return _process_env_step(observations, rewards, dones, extras)

        runner.alg.process_env_step = _checked_process_env_step

    if resume_path is not None:
        print(f"[INFO] Resuming from {resume_path}", flush=True)
        runner.load(resume_path)
    elif args_cli.init_actor:
        load_actor_checkpoint(runner, args_cli.init_actor, reset_std=args_cli.reset_actor_std)
        if args_cli.reset_actor_std:
            print("[INFO] Reset warm-started actor std to 1.0", flush=True)
        print(f"[INFO] Initialized actor weights from {args_cli.init_actor}", flush=True)

    runner.add_git_repo_to_log(__file__)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    tb2026_dir = os.path.join("logs", "tb2026")
    if agent_cfg.logger == "tensorboard" and os.path.isdir(tb2026_dir):
        run_link = os.path.join(tb2026_dir, os.path.basename(log_dir))
        if not os.path.lexists(run_link):
            os.symlink(os.path.abspath(log_dir), run_link, target_is_directory=True)

    # IsaacLab does not reset inside __init__ and OnPolicyRunner.learn() only calls
    # get_observations(), so the first observations would be the un-reset spawn state.
    if args_cli.task != GO2_FLAT_TORQUE_TASK_ID:
        env.reset()
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=args_cli.task not in (
            STAND_POS_JOINT_DEVIATION_TASK_ID,
            STAND_TORQUE_HOLD_TASK_ID,
            WALK_FLAT_TASK_ID,
            WALK_ROUGH_TASK_ID,
        ),
    )

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # This headless host hangs in the render teardown (ERROR_INCOMPATIBLE_DRIVER): the
    # process spins at 99 % CPU and keeps the GPU.  Results are already written, so exit
    # hard instead of calling env.close()/simulation_app.close().
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
