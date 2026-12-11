"""Evaluation of the decentralized policy (actor only) with greedy action selection."""
from dataclasses import dataclass

import numpy as np
import torch

from temer.envs.protocol import MultiAgentEnv
from temer.models.actor import RecurrentActor
from temer.tensors import observation_tensors


@dataclass(frozen=True)
class EvaluationConfig:
    num_episodes: int
    seed: int
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.num_episodes <= 0:
            raise ValueError("num_episodes must be positive")


@torch.no_grad()
def evaluate_policy(env: MultiAgentEnv, actor: RecurrentActor, config: EvaluationConfig, device: torch.device) -> list[dict[str, int | float]]:
    """Run until `num_episodes` episodes finished; one record per episode in completion order.

    environment_reward of an episode: sum over steps of the mean environment reward of the agents active at that step.
    """
    observation = env.reset(config.seed)
    hidden = actor.initial_hidden(env.num_envs, device)
    reset_mask = torch.ones((env.num_envs, env.spec.num_agents), device=device)
    episode_rewards = np.zeros(env.num_envs, dtype=np.float64)
    episode_lengths = np.zeros(env.num_envs, dtype=np.int64)
    records: list[dict[str, int | float]] = []
    while len(records) < config.num_episodes:
        tensors = observation_tensors(observation, device)
        actions, _, hidden = actor.act(
            tensors["local_vector"],
            tensors["local_entities"],
            tensors["local_entity_types"],
            tensors["local_entity_mask"],
            hidden,
            reset_mask,
            tensors["available_actions"],
            deterministic=config.deterministic,
        )
        active_agent_mask = observation.active_agent_mask.astype(bool)
        step = env.step(actions.cpu().numpy())
        step.validate(env.num_envs, env.spec)
        active_counts = active_agent_mask.sum(axis=1)
        if np.any(active_counts == 0):
            raise ValueError("evaluation encountered an environment without an active agent")
        episode_rewards += (step.reward * active_agent_mask).sum(axis=1) / active_counts
        episode_lengths += 1
        done = step.terminated | step.truncated
        for env_index in np.flatnonzero(done):
            if len(records) >= config.num_episodes:
                break
            records.append({"episode": len(records) + 1, "environment_reward": float(episode_rewards[env_index]), "episode_length": int(episode_lengths[env_index])})
        observation = env.reset_done(done)
        reset_mask = torch.as_tensor(~done, device=device).unsqueeze(1).expand(-1, env.spec.num_agents)
        episode_rewards[done] = 0.0
        episode_lengths[done] = 0
    return records


def summarize_evaluation(records: list[dict[str, int | float]]) -> dict:
    """Mean, std, min, median and max of the episode rewards and lengths."""
    if not records:
        raise ValueError("cannot summarize an empty evaluation")
    summary: dict = {"num_episodes": len(records)}
    for name in ("environment_reward", "episode_length"):
        values = np.asarray([record[name] for record in records], dtype=np.float64)
        summary[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "median": float(np.median(values)),
            "max": float(np.max(values)),
        }
    return summary
