"""Static environment contract and the batch containers exchanged between environments, storage and models.

Every environment exposes two representations of the same information:
- vector: one flat feature vector per agent (local observation) or per environment (global state);
- entity: a padded set of entity tokens with an integer type per token and a validity mask.
MAPPO uses the vector form, TEMER the entity form.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RepresentationSpec:
    """Vector and entity dimensions of one representation scope (local observation or global state).

    Token features of an entity of type k occupy the first `entity_type_dims[k]` of `entity_dim` columns; the rest is zero.
    """

    vector_dim: int
    num_entities: int
    entity_dim: int
    entity_type_dims: tuple[int, ...]

    def __post_init__(self) -> None:
        if min(self.vector_dim, self.num_entities, self.entity_dim) <= 0:
            raise ValueError(f"invalid representation spec: {self}")
        if not self.entity_type_dims or any(dim <= 0 or dim > self.entity_dim for dim in self.entity_type_dims):
            raise ValueError(f"invalid entity type dimensions: {self.entity_type_dims}")


@dataclass(frozen=True)
class EnvironmentSpec:
    """Static multi-agent observation, action and reward contract of one environment.

    `episode_horizon` is the maximum episode length H used by the horizon normalization of the guidance reward.
    `reward_scale` divides the environment reward before it enters the return (same value for every agent).
    """

    num_agents: int
    num_actions: int
    episode_horizon: int
    local: RepresentationSpec
    global_state: RepresentationSpec
    agent_ids: tuple[str, ...]
    reward_scale: float

    def __post_init__(self) -> None:
        if self.num_agents <= 0 or self.num_actions <= 1 or self.episode_horizon <= 0:
            raise ValueError(f"invalid environment dimensions: {self}")
        if len(self.agent_ids) != self.num_agents or len(set(self.agent_ids)) != self.num_agents:
            raise ValueError("agent_ids must be unique and match num_agents")
        if not np.isfinite(self.reward_scale) or self.reward_scale <= 0:
            raise ValueError(f"reward_scale must be positive and finite, got {self.reward_scale}")

    def reward_scales(self) -> np.ndarray:
        """Per-agent reward scales, shape [num_agents] (float32)."""
        return np.full(self.num_agents, float(self.reward_scale), dtype=np.float32)


@dataclass
class RepresentationBatch:
    """Aligned vector, entity-token, entity-type and entity-mask arrays of one representation scope."""

    vector: np.ndarray
    entities: np.ndarray
    entity_types: np.ndarray
    entity_mask: np.ndarray

    def validate(self, leading_shape: tuple[int, ...], spec: RepresentationSpec, name: str) -> None:
        """Validate array shapes and that masked tokens and unused type columns are zero."""
        expected_vector = (*leading_shape, spec.vector_dim)
        expected_entities = (*leading_shape, spec.num_entities, spec.entity_dim)
        expected_mask = (*leading_shape, spec.num_entities)
        if self.vector.shape != expected_vector:
            raise ValueError(f"{name}.vector has shape {self.vector.shape}, expected {expected_vector}")
        if self.entities.shape != expected_entities:
            raise ValueError(f"{name}.entities has shape {self.entities.shape}, expected {expected_entities}")
        if self.entity_types.shape != expected_mask:
            raise ValueError(f"{name}.entity_types has shape {self.entity_types.shape}, expected {expected_mask}")
        if self.entity_mask.shape != expected_mask:
            raise ValueError(f"{name}.entity_mask has shape {self.entity_mask.shape}, expected {expected_mask}")
        if not np.issubdtype(self.entity_types.dtype, np.integer):
            raise ValueError(f"{name}.entity_types must have an integer dtype")
        mask = self.entity_mask.astype(bool)
        if np.any(self.entity_types[~mask] != 0):
            raise ValueError(f"{name}.entity_types must be zero for masked entities")
        valid_types = self.entity_types[mask]
        if np.any((valid_types < 0) | (valid_types >= len(spec.entity_type_dims))):
            raise ValueError(f"{name}.entity_types contains an unsupported type id")
        for type_id, type_dim in enumerate(spec.entity_type_dims):
            selected = mask & (self.entity_types == type_id)
            if type_dim < spec.entity_dim and np.any(self.entities[selected][..., type_dim:] != 0.0):
                raise ValueError(f"{name}.entities type {type_id} contains values beyond dimension {type_dim}")


@dataclass
class EnvironmentBatch:
    """Observations of `num_envs` environments: local [envs, agents, ...], global [envs, ...], action and agent masks."""

    local: RepresentationBatch
    global_state: RepresentationBatch
    available_actions: np.ndarray
    active_agent_mask: np.ndarray

    def validate(self, num_envs: int, spec: EnvironmentSpec) -> None:
        """Validate observation shapes and active-agent invariants."""
        self.local.validate((num_envs, spec.num_agents), spec.local, "local")
        self.global_state.validate((num_envs,), spec.global_state, "global_state")
        if self.available_actions.shape != (num_envs, spec.num_agents, spec.num_actions):
            raise ValueError(f"invalid available_actions shape: {self.available_actions.shape}")
        if self.active_agent_mask.shape != (num_envs, spec.num_agents):
            raise ValueError(f"invalid active_agent_mask shape: {self.active_agent_mask.shape}")
        active = self.active_agent_mask.astype(bool)
        has_available_action = self.available_actions.astype(bool).any(axis=-1)
        local_has_entity = self.local.entity_mask.astype(bool).any(axis=-1)
        if np.any(active & ~has_available_action):
            raise ValueError("every active agent must have at least one available action")
        if np.any(active & ~local_has_entity):
            raise ValueError("every active agent must expose at least one valid local entity")
        if np.any(~active & has_available_action):
            raise ValueError("inactive agents must not expose available actions")
        if np.any(~active & local_has_entity):
            raise ValueError("inactive agents must not expose valid local entities")
        environment_is_active = active.any(axis=-1)
        global_has_entity = self.global_state.entity_mask.astype(bool).any(axis=-1)
        if np.any(environment_is_active & ~global_has_entity):
            raise ValueError("every active environment must expose at least one valid global entity")


@dataclass
class EnvironmentStep:
    """One vectorized transition. Episode ends are split into termination (no bootstrap) and truncation (bootstrap)."""

    observation: EnvironmentBatch
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    info: list[dict]

    def validate(self, num_envs: int, spec: EnvironmentSpec) -> None:
        """Validate transition shapes and mutually exclusive end flags."""
        self.observation.validate(num_envs, spec)
        if self.reward.shape != (num_envs, spec.num_agents):
            raise ValueError(f"invalid reward shape: {self.reward.shape}")
        if self.terminated.shape != (num_envs,):
            raise ValueError(f"invalid terminated shape: {self.terminated.shape}")
        if self.truncated.shape != (num_envs,):
            raise ValueError(f"invalid truncated shape: {self.truncated.shape}")
        if np.any(self.terminated & self.truncated):
            raise ValueError("a transition cannot be both terminated and truncated")
        if len(self.info) != num_envs:
            raise ValueError(f"info has length {len(self.info)}, expected {num_envs}")
