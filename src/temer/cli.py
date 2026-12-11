"""Command line: `temer train` and `temer eval`.

    python -m temer.cli train --config configs/mpe2/simple_spread/temer.yaml
    python -m temer.cli train --config <config> --resume <output_dir>/checkpoint_latest.pt
    python -m temer.cli eval  --config <config> --checkpoint <output_dir>/checkpoint.pt --output-dir <dir> --num-episodes 1000 --num-envs 8 --seed <run seed>

Paths in configurations are relative to the working directory.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from temer.checkpoint import load_actor_weights, load_training_checkpoint, save_checkpoint
from temer.config import load_config
from temer.evaluation import EvaluationConfig, evaluate_policy, summarize_evaluation
from temer.factory import build_training_session, make_actor, make_environment


def main() -> None:
    parser = argparse.ArgumentParser(description="TEMER and MAPPO on MPE2")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", help="train from scratch or resume from a checkpoint")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--resume", help="checkpoint_latest.pt of an interrupted run with the same configuration")
    eval_parser = subparsers.add_parser("eval", help="evaluate the greedy policy of a checkpoint")
    eval_parser.add_argument("--config", required=True)
    eval_parser.add_argument("--checkpoint", required=True, help="checkpoint of this repository or of the paper's runs")
    eval_parser.add_argument("--output-dir", required=True)
    eval_parser.add_argument("--num-episodes", type=int, required=True)
    eval_parser.add_argument("--num-envs", type=int, required=True)
    eval_parser.add_argument("--seed", type=int, required=True, help="environment seed (instance i uses seed + i); the paper used the run's training seed")
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = resolve_device(config["device"])
    if args.command == "train":
        train(config, device, args.resume)
    else:
        evaluate(config, args.checkpoint, Path(args.output_dir), args.num_episodes, args.num_envs, args.seed, device)


def seed_everything(seed: int) -> None:
    """Seed Python's `random` (PPO minibatch shuffling), NumPy and torch (initialization, sampling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    """`cpu` or `cuda[:index]`; no fallback."""
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda[:index]', got {name!r}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {name!r} requested, but CUDA is not available")
    return device


def train(config: dict, device: torch.device, resume_checkpoint: str | None) -> None:
    """Train for training.num_updates updates; metrics.jsonl gets one record per update.

    checkpoint_latest.pt is written every checkpoint_interval_updates, snapshots/checkpoint_update_<u>.pt at the
    snapshot fractions of the budget, checkpoint.pt at the end.
    """
    session = build_training_session(config, device)
    training = config["training"]
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    num_updates = int(training["num_updates"])
    checkpoint_interval = int(training["checkpoint_interval_updates"])
    log_interval = int(training["log_interval_updates"])
    if min(num_updates, checkpoint_interval, log_interval) <= 0:
        raise ValueError("training.num_updates, checkpoint_interval_updates and log_interval_updates must be positive")
    snapshot_updates = {max(1, round(float(fraction) * num_updates)) for fraction in training["snapshot_fractions"]}
    completed_update = 0
    if resume_checkpoint is not None:
        completed_update = load_training_checkpoint(resume_checkpoint, session, config, device)
        if completed_update > num_updates:
            raise ValueError(f"checkpoint completed update {completed_update}, beyond training.num_updates {num_updates}")
        _truncate_metrics(metrics_path, completed_update)
        print(json.dumps({"resumed_from": str(resume_checkpoint), "update": completed_update}))
    try:
        for update in range(completed_update + 1, num_updates + 1):
            record = {**session.train_update(), "update": update, "timestamp": datetime.now().astimezone().isoformat(timespec="seconds")}
            _append_jsonl(metrics_path, record)
            if update % log_interval == 0 or update == num_updates:
                print(json.dumps(record, sort_keys=True))
            if update % checkpoint_interval == 0:
                save_checkpoint(output_dir / "checkpoint_latest.pt", session, config, update)
            if update in snapshot_updates:
                save_checkpoint(output_dir / "snapshots" / f"checkpoint_update_{update:06d}.pt", session, config, update)
        save_checkpoint(output_dir / "checkpoint.pt", session, config, num_updates)
    finally:
        session.env.close()


def evaluate(config: dict, checkpoint: str, output_dir: Path, num_episodes: int, num_envs: int, seed: int, device: torch.device) -> None:
    """Greedy evaluation of the actor of `checkpoint`; writes episodes.jsonl and summary.json."""
    if num_envs <= 0:
        raise ValueError("--num-envs must be positive")
    env = make_environment(config["environment"], num_envs=num_envs)
    actor = make_actor(config, env.spec).to(device)
    state_dict, update = load_actor_weights(checkpoint, device)
    actor.load_state_dict(state_dict)
    try:
        records = evaluate_policy(env, actor, EvaluationConfig(num_episodes=num_episodes, seed=seed), device)
    finally:
        env.close()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "episodes.jsonl").write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")
    summary = {
        **summarize_evaluation(records),
        "checkpoint": str(checkpoint),
        "checkpoint_update": update,
        "num_envs": num_envs,
        "seed": seed,
        "deterministic": True,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("ab") as file:
        file.write((json.dumps(record, sort_keys=True) + "\n").encode("utf-8"))
        file.flush()
        os.fsync(file.fileno())


def _truncate_metrics(path: Path, completed_update: int) -> None:
    """Drop metric records after the resumed update."""
    if not path.exists():
        return
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and int(json.loads(line)["update"]) <= completed_update]
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(temporary_path, path)


if __name__ == "__main__":
    main()
