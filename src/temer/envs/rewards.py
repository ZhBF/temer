from typing import Literal

import numpy as np


RewardAggregation = Literal["shared", "sum"]


def broadcast_team_reward(
    agent_rewards: np.ndarray,
    active_agent_mask: np.ndarray,
    aggregation: RewardAggregation,
    task: str,
) -> tuple[np.ndarray, float]:
    """Resolve one scalar team objective and broadcast it to active agents."""
    agent_rewards = np.asarray(agent_rewards, dtype=np.float32)
    active_agent_mask = np.asarray(active_agent_mask, dtype=bool)
    if agent_rewards.ndim != 1:
        raise ValueError(f"{task} rewards must be one-dimensional, got {agent_rewards.shape}")
    if active_agent_mask.shape != agent_rewards.shape:
        raise ValueError(
            f"{task} active mask has shape {active_agent_mask.shape}, expected {agent_rewards.shape}"
        )
    active_rewards = agent_rewards[active_agent_mask]
    if active_rewards.size == 0:
        return np.zeros_like(agent_rewards), 0.0
    if not np.isfinite(active_rewards).all():
        raise ValueError(f"{task} produced non-finite active-agent rewards: {active_rewards}")

    if aggregation == "sum":
        team_reward = float(np.sum(active_rewards, dtype=np.float32))
    elif aggregation == "shared":
        if not np.allclose(active_rewards, active_rewards[0], atol=1e-6):
            raise ValueError(
                f"{task} is configured for shared rewards but produced {active_rewards.tolist()}"
            )
        team_reward = float(active_rewards[0])
    else:
        raise ValueError(f"unsupported reward aggregation {aggregation!r} for task {task!r}")

    broadcast_rewards = np.zeros_like(agent_rewards)
    broadcast_rewards[active_agent_mask] = team_reward
    return broadcast_rewards, team_reward
