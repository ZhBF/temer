"""Demonstration archives (read-only) and the transition dataset of the discriminator.

A demonstration archive is a compressed NPZ file of complete episodes without actions. Episode i stores, with the
key prefix `episode_{i:06d}_`, T + 1 observations and T transitions:

| key                   | shape                                   | meaning                                         |
|-----------------------|-----------------------------------------|-------------------------------------------------|
| local_vector          | [T+1, agents, local_vector_dim]         | local observations (vector form)                |
| local_entities        | [T+1, agents, local_entities, dim]      | local observations (entity tokens)              |
| local_entity_types    | [T+1, agents, local_entities]           | token types                                     |
| local_entity_mask     | [T+1, agents, local_entities]           | valid tokens                                    |
| global_vector         | [T+1, global_vector_dim]                | global state (vector form)                      |
| global_entities       | [T+1, global_entities, dim]             | global state (entity tokens)                    |
| global_entity_types   | [T+1, global_entities]                  | token types                                     |
| global_entity_mask    | [T+1, global_entities]                  | valid tokens                                    |
| available_actions     | [T+1, agents, num_actions]              | action availability                             |
| active_agent_mask     | [T+1, agents]                           | agents still running                            |
| environment_rewards   | [T, agents]                             | native environment rewards                      |
| terminated, truncated | [T]                                     | episode end type of each transition             |
| success               | []                                      | 1 / 0, or -1 when the task defines no success   |

plus `num_episodes` and string metadata (`metadata_keys`, `metadata_values`). TEMER's discriminator reads only the
global states and the episode-end flags.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

EPISODE_ARRAY_NAMES = (
    "local_vector",
    "local_entities",
    "local_entity_types",
    "local_entity_mask",
    "global_vector",
    "global_entities",
    "global_entity_types",
    "global_entity_mask",
    "available_actions",
    "active_agent_mask",
    "environment_rewards",
    "terminated",
    "truncated",
)


@dataclass
class EpisodeRecord:
    """One demonstration episode: T + 1 observations and T transitions (no actions)."""

    local_vector: np.ndarray
    local_entities: np.ndarray
    local_entity_types: np.ndarray
    local_entity_mask: np.ndarray
    global_vector: np.ndarray
    global_entities: np.ndarray
    global_entity_types: np.ndarray
    global_entity_mask: np.ndarray
    available_actions: np.ndarray
    active_agent_mask: np.ndarray
    environment_rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    success: bool | None

    @property
    def length(self) -> int:
        """Number of transitions T."""
        return int(self.terminated.shape[0])

    def validate(self) -> None:
        """Validate temporal shapes, episode-end flags and agent-mask invariants."""
        if self.terminated.ndim != 1 or self.truncated.shape != self.terminated.shape:
            raise ValueError("episode terminated / truncated must have shape (time,)")
        time_plus_one = self.length + 1
        num_agents = self.active_agent_mask.shape[1]
        state_arrays = (
            self.local_vector,
            self.local_entities,
            self.local_entity_types,
            self.local_entity_mask,
            self.global_vector,
            self.global_entities,
            self.global_entity_types,
            self.global_entity_mask,
            self.available_actions,
            self.active_agent_mask,
        )
        if any(array.shape[0] != time_plus_one for array in state_arrays):
            raise ValueError("episode state arrays must have length time + 1")
        for array in (self.local_vector, self.local_entities, self.local_entity_types, self.local_entity_mask, self.available_actions):
            if array.shape[1] != num_agents:
                raise ValueError("episode per-agent arrays must have leading shape (time + 1, agents)")
        if self.environment_rewards.shape != (self.length, num_agents):
            raise ValueError("episode environment_rewards must have shape (time, agents)")
        if self.local_entity_types.shape != self.local_entity_mask.shape or self.global_entity_types.shape != self.global_entity_mask.shape:
            raise ValueError("episode entity types must match entity masks")
        if np.any(self.terminated & self.truncated):
            raise ValueError("a transition cannot be both terminated and truncated")
        if not (self.terminated[-1] or self.truncated[-1]):
            raise ValueError("episode must end with terminated or truncated")
        active = self.active_agent_mask.astype(bool)
        unfinished_next = ~(self.terminated | self.truncated)
        if np.any(unfinished_next & ~active[1:].any(axis=-1)):
            raise ValueError("episode unfinished transitions must keep at least one active agent")
        if np.any(~active[:-1] & active[1:]):
            raise ValueError("episode active_agent_mask cannot respawn agents before episode reset")
        local_has_entity = self.local_entity_mask.astype(bool).any(axis=-1)
        has_available_action = self.available_actions.astype(bool).any(axis=-1)
        if np.any(active & ~local_has_entity) or np.any(active & ~has_available_action):
            raise ValueError("episode active agents must expose a valid local entity and an available action")
        if np.any(~active & local_has_entity) or np.any(~active & has_available_action):
            raise ValueError("episode inactive agents must not expose local entities or available actions")
        # The final state of a terminated episode is never read (transitions into it use the absorbing state).
        read_states = np.ones(time_plus_one, dtype=bool)
        read_states[-1] = not bool(self.terminated[-1])
        if np.any(read_states & ~self.global_entity_mask.astype(bool).any(axis=-1)):
            raise ValueError("episode global states must expose at least one valid entity (except a terminated episode's final state)")


class EpisodeArchive:
    """Validated demonstration episodes and string metadata loaded from an NPZ archive."""

    def __init__(self, episodes: list[EpisodeRecord], metadata: dict[str, str]):
        if not episodes:
            raise ValueError("episode archive cannot be empty")
        for episode in episodes:
            episode.validate()
        self.episodes = episodes
        self.metadata = metadata

    @classmethod
    def load(cls, path: str | Path) -> "EpisodeArchive":
        """Load and validate an archive; it must not contain actions."""
        with np.load(path, allow_pickle=False) as archive:
            if any(name.endswith("_actions") and not name.endswith("_available_actions") for name in archive.files):
                raise ValueError(f"{path} contains actions; TEMER demonstrations are action-free")
            num_episodes = int(archive["num_episodes"])
            episodes = []
            for index in range(num_episodes):
                prefix = f"episode_{index:06d}_"
                success_value = int(archive[prefix + "success"])
                arrays = {name: archive[prefix + name].copy() for name in EPISODE_ARRAY_NAMES}
                episodes.append(EpisodeRecord(**arrays, success=None if success_value < 0 else bool(success_value)))
            metadata = dict(zip(archive["metadata_keys"].tolist(), archive["metadata_values"].tolist()))
        return cls(episodes, metadata)


class TransitionDataset(Dataset):
    """Global-state transitions of all demonstration episodes, with one absorbing self-loop per terminated episode."""

    def __init__(self, archive: EpisodeArchive):
        self.archive = archive
        self.indices: list[tuple[int, int, str]] = []
        for episode_index, episode in enumerate(archive.episodes):
            self.indices.extend((episode_index, step, "real") for step in range(episode.length))
            if episode.terminated[-1]:
                # One self-loop per terminal event keeps absorbing samples balanced with terminal transitions
                # without materializing horizon-sized absorbing tails.
                self.indices.append((episode_index, episode.length - 1, "absorbing"))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """One real or absorbing transition with keys state_*, next_state_*, is_absorbing, next_is_absorbing."""
        episode_index, step, kind = self.indices[index]
        episode = self.archive.episodes[episode_index]
        if kind == "real":
            state_index, next_index = step, step + 1
            is_absorbing, next_is_absorbing = False, bool(episode.terminated[step])
        else:
            state_index = next_index = step + 1
            is_absorbing = next_is_absorbing = True
        state = self._global_state(episode, state_index, is_absorbing)
        next_state = self._global_state(episode, next_index, next_is_absorbing)
        return {
            **{f"state_{key}": value for key, value in state.items()},
            **{f"next_state_{key}": value for key, value in next_state.items()},
            "is_absorbing": torch.tensor(float(is_absorbing)),
            "next_is_absorbing": torch.tensor(float(next_is_absorbing)),
        }

    @staticmethod
    def _global_state(episode: EpisodeRecord, index: int, absorbing: bool) -> dict[str, torch.Tensor]:
        """Recorded global state, or the canonical absorbing state (zero tokens, only token 0 valid, type 0)."""
        if absorbing:
            entities = np.zeros_like(episode.global_entities[index])
            entity_types = np.zeros_like(episode.global_entity_types[index])
            entity_mask = np.zeros_like(episode.global_entity_mask[index])
            entity_mask[0] = True
        else:
            entities = episode.global_entities[index]
            entity_types = episode.global_entity_types[index]
            entity_mask = episode.global_entity_mask[index]
        return {
            "entities": torch.as_tensor(entities, dtype=torch.float32),
            "entity_types": torch.as_tensor(entity_types, dtype=torch.long),
            "entity_mask": torch.as_tensor(entity_mask, dtype=torch.bool),
        }
