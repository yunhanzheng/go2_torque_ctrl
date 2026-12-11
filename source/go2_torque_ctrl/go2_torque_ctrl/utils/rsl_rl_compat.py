"""Compatibility helpers for Isaac Lab's RSL-RL 3.x and split-model RSL-RL forks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from packaging import version


def normalize_runner_cfg(agent_cfg, installed_version: str):
    """Apply the SAC fork's config migration when that helper is installed."""
    try:
        current_version = version.parse(installed_version)
    except version.InvalidVersion:
        return agent_cfg
    if current_version < version.parse("4.0.0"):
        return agent_cfg
    try:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    except ImportError:
        return agent_cfg
    return handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)


def load_actor_checkpoint(runner, checkpoint_path: str | Path, reset_std: bool = False) -> None:
    """Load actor weights from a split or combined RSL-RL checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_state, noise_state = _extract_actor_state(checkpoint)
    actor = _get_actor(runner)
    actor_target = actor.state_dict()

    mapped_actor = _map_network_state(actor_state, actor_target, ("mlp.", "actor."))
    actor.load_state_dict(mapped_actor, strict=False)
    _load_policy_noise(runner, noise_state, reset_std)


def load_runner_checkpoint(runner, checkpoint_path: str | Path) -> None:
    """Load a full policy from either Isaac Lab RSL-RL checkpoint layout."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in checkpoint:
        runner.load(str(checkpoint_path), load_optimizer=False)
        return

    if "actor_state_dict" not in checkpoint or "critic_state_dict" not in checkpoint:
        raise ValueError(f"Unsupported RSL-RL checkpoint format: {checkpoint_path}")

    policy = _get_policy(runner)
    if policy is None:
        actor = _get_actor(runner)
        critic = _get_critic(runner)
        actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
        critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
        return

    policy_state = policy.state_dict()
    actor_state = _map_network_state(
        checkpoint["actor_state_dict"], policy_state, ("actor.", "mlp."), target_prefix="actor."
    )
    critic_state = _map_network_state(
        checkpoint["critic_state_dict"], policy_state, ("critic.", "mlp."), target_prefix="critic."
    )
    policy_state.update(actor_state)
    policy_state.update(critic_state)
    _copy_noise_state(policy_state, checkpoint["actor_state_dict"])
    policy.load_state_dict(policy_state, strict=True)


def _extract_actor_state(checkpoint: Mapping) -> tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]]:
    if "actor_state_dict" in checkpoint:
        actor_state = checkpoint["actor_state_dict"]
    elif "model_state_dict" in checkpoint:
        actor_state = {
            key.removeprefix("actor."): value
            for key, value in checkpoint["model_state_dict"].items()
            if key.startswith("actor.")
        }
        for key in ("std", "log_std"):
            if key in checkpoint["model_state_dict"]:
                actor_state[key] = checkpoint["model_state_dict"][key]
    elif "model" in checkpoint:
        actor_state = checkpoint["model"]
    else:
        actor_state = checkpoint

    noise_state = {key: actor_state[key] for key in ("std", "log_std") if key in actor_state}
    return actor_state, noise_state


def _get_actor(runner):
    actor = getattr(runner.alg, "actor", None)
    if actor is not None:
        return actor
    policy = _get_policy(runner)
    if policy is not None:
        return policy.actor
    raise ValueError("The RSL-RL runner exposes no actor module.")


def _get_critic(runner):
    critic = getattr(runner.alg, "critic", None)
    if critic is not None:
        return critic
    policy = _get_policy(runner)
    if policy is not None:
        return policy.critic
    raise ValueError("The RSL-RL runner exposes no critic module.")


def _get_policy(runner):
    policy = getattr(runner.alg, "policy", None)
    if policy is not None:
        return policy
    return getattr(runner.alg, "actor_critic", None)


def _map_network_state(
    source: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    prefixes: tuple[str, ...],
    target_prefix: str = "",
) -> dict[str, torch.Tensor]:
    target_network = {
        key: value
        for key, value in target.items()
        if key.startswith(target_prefix)
        and key.removeprefix(target_prefix) not in ("std", "log_std")
        and (
            not target_prefix
            or key.removeprefix(target_prefix).startswith(("mlp.", "0.", "2.", "4.", "6."))
        )
    }
    mapped: dict[str, torch.Tensor] = {}
    for key, value in source.items():
        if key in ("std", "log_std"):
            continue
        candidates = [key]
        candidates.extend(key.removeprefix(prefix) for prefix in prefixes if key.startswith(prefix))
        target_key = next(
            (
                target_prefix + candidate
                for candidate in candidates
                if target_prefix + candidate in target_network
            ),
            None,
        )
        if target_key is not None:
            mapped[target_key] = value

    missing = target_network.keys() - mapped.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing actor or critic tensors: {sorted(missing)}")
    for key, value in mapped.items():
        if target_network[key].shape != value.shape:
            raise ValueError(
                f"Checkpoint tensor {key} has shape {tuple(value.shape)}, "
                f"expected {tuple(target_network[key].shape)}."
            )
    return mapped


def _load_policy_noise(runner, source: Mapping[str, torch.Tensor], reset_std: bool) -> None:
    policy = _get_policy(runner)
    actor = _get_actor(runner)
    owner = actor if any(key in actor.state_dict() for key in ("std", "log_std")) else policy
    if owner is None:
        if source:
            raise ValueError("The RSL-RL policy has no action-noise parameter.")
        return

    state = owner.state_dict()
    target_key = next((key for key in ("std", "log_std") if key in state), None)
    if target_key is None:
        if source:
            raise ValueError("The RSL-RL policy has no action-noise parameter.")
        return
    value = None
    if reset_std:
        value = torch.ones_like(state[target_key]) if target_key == "std" else torch.zeros_like(state[target_key])
    elif target_key in source:
        value = source[target_key]
    elif target_key == "log_std" and "std" in source:
        std = source["std"]
        if not torch.isfinite(std).all() or not (std > 0).all():
            raise ValueError("Actor checkpoint standard deviations must be finite and positive.")
        value = std.log()
    elif target_key == "std" and "log_std" in source:
        value = source["log_std"].exp()

    if value is None:
        return
    if not torch.isfinite(value).all() or (target_key == "std" and not (value > 0).all()):
        raise ValueError(f"Actor checkpoint has an invalid {target_key} tensor.")
    state[target_key] = value
    owner.load_state_dict(state, strict=True)


def _copy_noise_state(target: dict[str, torch.Tensor], source: Mapping[str, torch.Tensor]) -> None:
    if "std" in source:
        if "std" in target:
            target["std"] = source["std"]
        elif "log_std" in target:
            std = source["std"]
            if not torch.isfinite(std).all() or not (std > 0).all():
                raise ValueError("Actor checkpoint standard deviations must be finite and positive.")
            target["log_std"] = std.log()
    elif "log_std" in source:
        if "log_std" in target:
            target["log_std"] = source["log_std"]
        elif "std" in target:
            target["std"] = source["log_std"].exp()
