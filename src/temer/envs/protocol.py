from typing import Protocol

import numpy as np

from temer.specs import EnvironmentBatch, EnvironmentSpec, EnvironmentStep


class MultiAgentEnv(Protocol):
    """Vectorized environment contract consumed by training and evaluation."""

    spec: EnvironmentSpec
    num_envs: int

    def reset(self, seed: int | None = None) -> EnvironmentBatch:
        """Start every environment instance and return initial observations."""
        ...

    def step(self, actions: np.ndarray) -> EnvironmentStep:
        """Advance every environment instance by one transition (actions: [num_envs, num_agents])."""
        ...

    def reset_done(self, done: np.ndarray) -> EnvironmentBatch:
        """Reset only finished instances while keeping the observations of unfinished ones."""
        ...

    def close(self) -> None:
        """Release environment processes."""
        ...
