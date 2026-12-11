"""Experiment configuration: one complete YAML file per run, validated before anything is built.

Every key is required; unknown keys are rejected. `algorithm` selects the method:
- mappo: vector actor and critic, environment reward only;
- temer: entity actor and critic, plus the transition discriminator and its guidance reward (sections
  `discriminator` and the guidance keys of `training` are required for temer and rejected for mappo).
"""
from pathlib import Path
from typing import Any

import yaml

ALGORITHMS = ("mappo", "temer")
# Representation of the actor and critic of each algorithm (the discriminator is always entity-based).
ALGORITHM_REPRESENTATION = {"mappo": "vector", "temer": "entity"}

SCHEMA: dict[str, Any] = {
    "algorithm": str,
    "seed": int,
    "device": str,
    "output_dir": str,
    "environment": {"name": str, "task": str, "num_envs": int, "reward_scale": float, "delayed_reward": bool},
    "actor": {"hidden_dim": int, "encoder_layers": int, "recurrent_layers": int, "learning_rate": float},
    "critic": {"hidden_dim": int, "encoder_layers": int, "recurrent_layers": int, "learning_rate": float},
    "mappo": {
        "clip_ratio": float,
        "ppo_epochs": int,
        "num_mini_batches": int,
        "chunk_length": int,
        "entropy_coefficient": float,
        "value_loss_coefficient": float,
        "max_grad_norm": float,
        "huber_delta": float,
    },
    "training": {
        "num_updates": int,
        "rollout_horizon": int,
        "gamma": float,
        "gae_lambda": float,
        "checkpoint_interval_updates": int,
        "log_interval_updates": int,
        "snapshot_fractions": list,
    },
}
TEMER_SCHEMA: dict[str, Any] = {
    "discriminator": {"hidden_dim": int, "encoder_layers": int, "learning_rate": float, "max_grad_norm": float, "demonstrations": str},
}
TEMER_TRAINING_SCHEMA: dict[str, Any] = {"guidance_alpha": float, "discriminator_updates": int, "discriminator_batch_size": int}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate one experiment configuration."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"configuration root must be a mapping: {path}")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Fail on missing keys, unknown keys, wrong types and algorithm-inconsistent sections."""
    algorithm = config.get("algorithm")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {algorithm!r}")
    schema = dict(SCHEMA)
    if algorithm == "temer":
        schema.update(TEMER_SCHEMA)
        schema["training"] = {**SCHEMA["training"], **TEMER_TRAINING_SCHEMA}
    _check_mapping(config, schema, "root")
    if config["environment"]["name"] != "mpe2":
        raise ValueError(f"environment.name must be 'mpe2', got {config['environment']['name']!r}")
    fractions = config["training"]["snapshot_fractions"]
    if any(not isinstance(fraction, float) or not 0.0 < fraction <= 1.0 for fraction in fractions):
        raise ValueError(f"training.snapshot_fractions must be floats in (0, 1], got {fractions}")


def _check_mapping(value: Any, schema: dict[str, Any], name: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    missing = sorted(set(schema) - set(value))
    unknown = sorted(set(value) - set(schema))
    if missing or unknown:
        raise ValueError(f"{name}: missing keys {missing}, unknown keys {unknown}")
    for key, expected in schema.items():
        item = value[key]
        if isinstance(expected, dict):
            _check_mapping(item, expected, f"{name}.{key}")
        elif expected is float:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"{name}.{key} must be a number, got {item!r}")
        elif expected is int:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"{name}.{key} must be an integer, got {item!r}")
        elif not isinstance(item, expected):
            raise ValueError(f"{name}.{key} must be of type {expected.__name__}, got {item!r}")
