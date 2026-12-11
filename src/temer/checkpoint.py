"""Training checkpoints (resume at update boundaries) and actor loading for evaluation.

A checkpoint holds the configuration, all network and optimizer states, the value normalizer and the Python, NumPy
and torch RNG states. Environment simulator states and recurrent hidden states are not saved: a resumed run restarts
its environments from `seed` and zero hidden states, so it is not a bitwise continuation of an uninterrupted run.
"""
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from temer.training.session import TrainingSession

CHECKPOINT_FORMAT = "temer-public-1"
# Configuration entries that must not change across a resume (output_dir, training.num_updates and the checkpoint and
# log intervals may change).
RESUME_FIXED_KEYS = ("algorithm", "seed", "device", "environment", "actor", "critic", "mappo", "discriminator")
RESUME_FIXED_TRAINING_KEYS = ("rollout_horizon", "gamma", "gae_lambda", "guidance_alpha", "discriminator_updates", "discriminator_batch_size")


def save_checkpoint(path: str | Path, session: TrainingSession, config: dict, update: int) -> None:
    """Atomically save everything needed to resume after `update` completed updates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "update": int(update),
        "config": config,
        "actor": session.actor.state_dict(),
        "critic": session.critic.state_dict(),
        "actor_optimizer": session.mappo.actor_optimizer.state_dict(),
        "critic_optimizer": session.mappo.critic_optimizer.state_dict(),
        "value_norm": session.mappo.value_norm.state_dict(),
        "rng_state": _capture_rng_state(session.device),
    }
    if session.discriminator is not None:
        payload["discriminator"] = session.discriminator.discriminator.state_dict()
        payload["discriminator_optimizer"] = session.discriminator.optimizer.state_dict()
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def load_training_checkpoint(path: str | Path, session: TrainingSession, config: dict, device: torch.device) -> int:
    """Restore a checkpoint of this repository into a freshly built session; returns the completed update."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a training checkpoint of this repository (format {payload.get('format')!r})")
    saved, current = payload["config"], config
    changed = [key for key in RESUME_FIXED_KEYS if saved.get(key) != current.get(key)]
    changed += [f"training.{key}" for key in RESUME_FIXED_TRAINING_KEYS if saved["training"].get(key) != current["training"].get(key)]
    if changed:
        raise ValueError(f"resume configuration differs from the checkpoint in: {', '.join(changed)}")
    session.actor.load_state_dict(payload["actor"])
    session.critic.load_state_dict(payload["critic"])
    session.mappo.actor_optimizer.load_state_dict(payload["actor_optimizer"])
    session.mappo.critic_optimizer.load_state_dict(payload["critic_optimizer"])
    session.mappo.value_norm.load_state_dict(payload["value_norm"])
    if session.discriminator is not None:
        session.discriminator.discriminator.load_state_dict(payload["discriminator"])
        session.discriminator.optimizer.load_state_dict(payload["discriminator_optimizer"])
    _restore_rng_state(payload["rng_state"], device)
    return int(payload["update"])


def load_actor_weights(path: str | Path, device: torch.device) -> tuple[dict[str, torch.Tensor], int]:
    """Actor state dict and completed update of a checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a checkpoint of this repository (format {payload.get('format')!r})")
    return payload["actor"], int(payload["update"])


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def _restore_rng_state(rng_state: dict[str, Any], device: torch.device) -> None:
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"].cpu())
    if device.type != "cuda":
        return
    cuda_states = rng_state["torch_cuda"]
    if cuda_states is None or len(cuda_states) != torch.cuda.device_count():
        raise ValueError("the checkpoint's CUDA RNG states do not match the visible CUDA devices")
    torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
