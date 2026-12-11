"""Rollout storage for recurrent MAPPO with a centralized team-value critic.

Array layout: [time(+1), num_envs, num_agents, ...] for per-agent data, [time(+1), num_envs, ...] for global data.
Index t + 1 holds the observation after the environment reset of finished environments; the transition-next
observation (before any reset) of step t is stored separately in `transition_next_*`, which the discriminator uses.
"""
from dataclasses import dataclass

import numpy as np
import torch

from temer.specs import EnvironmentBatch, EnvironmentSpec


@dataclass
class ActorSequenceBatch:
    """Time-major recurrent actor sequences: fields [chunk_length, num_sequences, ...]."""

    vector: torch.Tensor
    entities: torch.Tensor
    entity_types: torch.Tensor
    entity_mask: torch.Tensor
    available_actions: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    active_mask: torch.Tensor
    reset_mask: torch.Tensor
    initial_hidden: torch.Tensor


@dataclass
class CriticSequenceBatch:
    """Time-major recurrent critic sequences: fields [chunk_length, num_sequences, ...]."""

    vector: torch.Tensor
    entities: torch.Tensor
    entity_types: torch.Tensor
    entity_mask: torch.Tensor
    old_values: torch.Tensor
    returns: torch.Tensor
    active_mask: torch.Tensor
    reset_mask: torch.Tensor
    initial_hidden: torch.Tensor


@dataclass(frozen=True)
class RecurrentChunk:
    """One fixed-length rollout window of one environment."""

    env_index: int
    start: int


class RolloutStorage:
    """Stores one vectorized rollout and builds recurrent PPO sequences."""

    def __init__(
        self,
        horizon: int,
        num_envs: int,
        env_spec: EnvironmentSpec,
        actor_hidden_dim: int,
        actor_recurrent_layers: int,
        critic_hidden_dim: int,
        critic_recurrent_layers: int,
        chunk_length: int,
    ):
        """`chunk_length` is the recurrent PPO chunk length and must divide the rollout horizon. Recurrent states are
        only needed (and stored) at chunk starts, where PPO re-initializes the recurrent networks."""
        self.horizon = int(horizon)
        self.num_envs = int(num_envs)
        self.chunk_length = int(chunk_length)
        if self.chunk_length <= 0 or self.horizon % self.chunk_length:
            raise ValueError(f"chunk length {chunk_length} must be positive and divide the rollout horizon {horizon}")
        self.env_spec = env_spec
        self.step = 0
        t, n, a = self.horizon, num_envs, env_spec.num_agents
        self.local_vector = np.zeros((t + 1, n, a, env_spec.local.vector_dim), np.float32)
        self.local_entities = np.zeros((t + 1, n, a, env_spec.local.num_entities, env_spec.local.entity_dim), np.float32)
        self.local_entity_types = np.zeros((t + 1, n, a, env_spec.local.num_entities), np.int64)
        self.local_entity_mask = np.zeros((t + 1, n, a, env_spec.local.num_entities), bool)
        self.global_vector = np.zeros((t + 1, n, env_spec.global_state.vector_dim), np.float32)
        self.global_entities = np.zeros((t + 1, n, env_spec.global_state.num_entities, env_spec.global_state.entity_dim), np.float32)
        self.global_entity_types = np.zeros((t + 1, n, env_spec.global_state.num_entities), np.int64)
        self.global_entity_mask = np.zeros((t + 1, n, env_spec.global_state.num_entities), bool)
        self.transition_next_global_vector = np.zeros((t, n, env_spec.global_state.vector_dim), np.float32)
        self.transition_next_global_entities = np.zeros((t, n, env_spec.global_state.num_entities, env_spec.global_state.entity_dim), np.float32)
        self.transition_next_global_entity_types = np.zeros((t, n, env_spec.global_state.num_entities), np.int64)
        self.transition_next_global_entity_mask = np.zeros((t, n, env_spec.global_state.num_entities), bool)
        self.available_actions = np.ones((t + 1, n, a, env_spec.num_actions), bool)
        self.active_mask = np.ones((t + 1, n, a), np.float32)
        self.reset_mask = np.ones((t + 1, n, a), np.float32)
        self.actions = np.zeros((t, n, a), np.int64)
        self.old_log_probs = np.zeros((t, n, a), np.float32)
        self.environment_rewards = np.zeros((t, n, a), np.float32)
        self.guidance_rewards = np.zeros((t, n, a), np.float32)
        self.rewards = np.zeros((t, n, a), np.float32)
        self.terminated = np.zeros((t, n), bool)
        self.truncated = np.zeros((t, n), bool)
        self.values = np.zeros((t + 1, n), np.float32)
        # bootstrap_values[t] = V(transition-next observation) is computed by the session only at steps where some
        # environment finished (bootstrap_computed[t]); otherwise it equals values[t + 1] and is taken from there.
        self.bootstrap_values = np.zeros((t, n), np.float32)
        self.bootstrap_computed = np.zeros(t, bool)
        self.returns = np.zeros((t + 1, n), np.float32)
        self.advantages = np.zeros((t, n, a), np.float32)
        # Recurrent states at chunk starts only: index k holds the state entering step k * chunk_length.
        num_starts = t // self.chunk_length
        self.actor_hidden = np.zeros((num_starts, actor_recurrent_layers, n, a, actor_hidden_dim), np.float32)
        self.critic_hidden = np.zeros((num_starts, critic_recurrent_layers, n, critic_hidden_dim), np.float32)

    def set_initial(self, observation: EnvironmentBatch, actor_hidden: torch.Tensor, critic_hidden: torch.Tensor) -> None:
        """Write the observation and recurrent states entering step zero."""
        if self.step != 0:
            raise RuntimeError("initial observation can only be set at step zero")
        observation.validate(self.num_envs, self.env_spec)
        if np.any(~observation.active_agent_mask.astype(bool).any(axis=-1)):
            raise ValueError("initial observation must contain at least one active agent per environment")
        self._write_observation(0, observation)
        self._write_hidden(0, actor_hidden, critic_hidden)

    def insert(
        self,
        next_observation: EnvironmentBatch,
        transition_next_observation: EnvironmentBatch,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        environment_rewards: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        values: torch.Tensor,
        bootstrap_values: torch.Tensor | None,
        next_actor_hidden: torch.Tensor,
        next_critic_hidden: torch.Tensor,
    ) -> None:
        """Append one transition, the next observation (after resets) and the next recurrent states.

        `bootstrap_values` (critic values of the transition-next observations) is required when any environment
        finished at this step and must be None otherwise: then no environment was reset or had its hidden state
        cleared, so V(transition-next observation) is exactly the value stored for the next step.
        """
        if self.step >= self.horizon:
            raise RuntimeError("rollout storage is full")
        index = self.step
        env_reset_mask = self._validate_insert_inputs(
            index, next_observation, transition_next_observation, actions, log_probs, environment_rewards, terminated, truncated, values, bootstrap_values
        )
        self.actions[index] = actions.detach().cpu().numpy()
        self.old_log_probs[index] = log_probs.detach().cpu().numpy()
        self.environment_rewards[index] = environment_rewards
        self.rewards[index] = environment_rewards
        self.terminated[index] = terminated
        self.truncated[index] = truncated
        self.values[index] = values.detach().cpu().numpy()
        self.bootstrap_computed[index] = bootstrap_values is not None
        if bootstrap_values is not None:
            self.bootstrap_values[index] = bootstrap_values.detach().cpu().numpy()
        self.transition_next_global_vector[index] = transition_next_observation.global_state.vector
        self.transition_next_global_entities[index] = transition_next_observation.global_state.entities
        self.transition_next_global_entity_types[index] = transition_next_observation.global_state.entity_types
        self.transition_next_global_entity_mask[index] = transition_next_observation.global_state.entity_mask
        self._write_observation(index + 1, next_observation)
        self.reset_mask[index + 1] = env_reset_mask[:, None]
        self._write_hidden(index + 1, next_actor_hidden, next_critic_hidden)
        self.step += 1

    def _validate_insert_inputs(
        self,
        index: int,
        next_observation: EnvironmentBatch,
        transition_next_observation: EnvironmentBatch,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        environment_rewards: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        values: torch.Tensor,
        bootstrap_values: torch.Tensor | None,
    ) -> np.ndarray:
        """Validate one transition and return the per-environment reset mask of the next step (0 = episode start)."""
        next_observation.validate(self.num_envs, self.env_spec)
        transition_next_observation.validate(self.num_envs, self.env_spec)
        agent_shape = (self.num_envs, self.env_spec.num_agents)
        env_shape = (self.num_envs,)
        for name, tensor, expected in (("actions", actions, agent_shape), ("log_probs", log_probs, agent_shape), ("values", values, env_shape)):
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {expected}")
        if environment_rewards.shape != agent_shape:
            raise ValueError(f"environment_rewards has shape {environment_rewards.shape}, expected {agent_shape}")
        if terminated.shape != env_shape or truncated.shape != env_shape:
            raise ValueError(f"terminated / truncated must have shape {env_shape}")
        if bootstrap_values is None:
            if np.any(terminated | truncated):
                raise ValueError("bootstrap_values are required at steps where an environment finished")
        elif tuple(bootstrap_values.shape) != env_shape:
            raise ValueError(f"bootstrap_values has shape {tuple(bootstrap_values.shape)}, expected {env_shape}")
        if np.any(terminated & truncated):
            raise ValueError("a transition cannot be both terminated and truncated")
        env_reset_mask = ~(terminated | truncated)
        next_active = next_observation.active_agent_mask.astype(bool)
        if np.any(env_reset_mask & ~next_active.any(axis=-1)):
            raise ValueError("unfinished environments must contain at least one active agent")
        revived_agents = (~self.active_mask[index].astype(bool)) & next_active
        if np.any(revived_agents & env_reset_mask[:, None]):
            raise ValueError("an agent became active again within an unfinished episode; death masking assumes agents do not respawn")
        return env_reset_mask

    def finish(self, next_values: torch.Tensor) -> None:
        """Store the critic values of the observation after the last step (bootstrap of the final step)."""
        if self.step != self.horizon:
            raise RuntimeError(f"rollout has {self.step} steps, expected {self.horizon}")
        self.values[-1] = next_values.detach().cpu().numpy()

    def normalize_environment_rewards(self) -> None:
        """MAPPO reward: r_t = r_env / reward_scale."""
        reward_scales = self.env_spec.reward_scales().reshape(1, 1, -1)
        self.rewards[:] = self.environment_rewards / reward_scales

    def apply_guidance_rewards(self, guidance_rewards: np.ndarray, alpha: float, horizon_scale: float) -> None:
        """TEMER reward: r_t^i = r_env / reward_scale + alpha * eta_H * m_t^i * r_t^imit.

        `guidance_rewards` [time, envs, agents] already carry the active-agent mask m_t^i; `horizon_scale` is eta_H.
        """
        if guidance_rewards.shape != self.environment_rewards.shape:
            raise ValueError(f"guidance reward shape {guidance_rewards.shape} does not match the rollout")
        self.guidance_rewards[:] = guidance_rewards
        reward_scales = self.env_spec.reward_scales().reshape(1, 1, -1)
        normalized_environment = self.environment_rewards / reward_scales
        self.rewards[:] = normalized_environment + alpha * horizon_scale * guidance_rewards

    def compute_returns(self, gamma: float, gae_lambda: float, value_denormalizer) -> None:
        """Team GAE with separate termination and truncation.

        A termination stops bootstrapping (no value after it); a truncation (time limit) bootstraps from the value of
        the transition-next observation. Both end the GAE trace. Advantages are broadcast to the active agents.
        """
        team_rewards = self._team_rewards()
        values = value_denormalizer(self.values)
        bootstrap_values = value_denormalizer(self.bootstrap_values)
        gae = np.zeros_like(values[0])
        for step in reversed(range(self.horizon)):
            next_values = bootstrap_values[step] if self.bootstrap_computed[step] else values[step + 1]
            bootstrap_mask = (~self.terminated[step]).astype(np.float32)
            trace_mask = (~(self.terminated[step] | self.truncated[step])).astype(np.float32)
            delta = team_rewards[step] + gamma * bootstrap_mask * next_values - values[step]
            gae = delta + gamma * gae_lambda * trace_mask * gae
            env_active = np.any(self.active_mask[step].astype(bool), axis=-1).astype(np.float32)
            gae *= env_active
            self.advantages[step] = gae[:, None] * self.active_mask[step]
            self.returns[step] = gae + values[step]
        self.returns[-1] = values[-1]

    def _team_rewards(self) -> np.ndarray:
        """[time, envs] reward shared by all active agents of each transition (validated to be shared)."""
        team_rewards = np.zeros((self.horizon, self.num_envs), np.float32)
        for step in range(self.horizon):
            for env_index in range(self.num_envs):
                active = self.active_mask[step, env_index].astype(bool)
                rewards = self.rewards[step, env_index, active]
                if rewards.size == 0:
                    continue
                if not np.allclose(rewards, rewards[0], atol=1e-6):
                    raise ValueError("the centralized team-value critic requires identical rewards for all active agents")
                team_rewards[step, env_index] = rewards[0]
        return team_rewards

    def _write_observation(self, index: int, observation: EnvironmentBatch) -> None:
        self.local_vector[index] = observation.local.vector
        self.local_entities[index] = observation.local.entities
        self.local_entity_types[index] = observation.local.entity_types
        self.local_entity_mask[index] = observation.local.entity_mask
        self.global_vector[index] = observation.global_state.vector
        self.global_entities[index] = observation.global_state.entities
        self.global_entity_types[index] = observation.global_state.entity_types
        self.global_entity_mask[index] = observation.global_state.entity_mask
        self.available_actions[index] = observation.available_actions
        self.active_mask[index] = observation.active_agent_mask

    def _write_hidden(self, index: int, actor_hidden: torch.Tensor, critic_hidden: torch.Tensor) -> None:
        """Store the recurrent states entering step `index` if it starts a chunk (others are never read).

        actor_hidden: [layers, envs * agents, hidden]; critic_hidden: [layers, envs, hidden].
        """
        if index % self.chunk_length or index >= self.horizon:
            return
        slot = index // self.chunk_length
        target = self.actor_hidden
        target[slot] = actor_hidden.detach().cpu().numpy().reshape(target.shape[1], self.num_envs, target.shape[3], target.shape[4])
        self.critic_hidden[slot] = critic_hidden.detach().cpu().numpy()

    def normalized_advantages(self) -> np.ndarray:
        """Advantages normalized over active-agent samples only (inactive samples stay zero)."""
        active = self.active_mask[:-1].astype(bool)
        values = self.advantages[active]
        if values.size == 0:
            raise ValueError("rollout contains no active agent samples")
        normalized = (self.advantages - values.mean()) / (values.std() + 1e-5)
        return normalized * self.active_mask[:-1]

    def recurrent_chunks(self) -> list[RecurrentChunk]:
        """Every environment rollout split into windows of chunk_length steps (environment-major order)."""
        return [RecurrentChunk(env_index, start) for env_index in range(self.num_envs) for start in range(0, self.horizon, self.chunk_length)]

    def chunk_position(self, chunk: RecurrentChunk) -> int:
        """Position of a chunk in `recurrent_chunks` order, i.e. its sequence index in the batches built below."""
        return chunk.env_index * (self.horizon // self.chunk_length) + chunk.start // self.chunk_length

    def actor_sequence_batch(self, device: torch.device) -> ActorSequenceBatch:
        """Actor sequences of every chunk and agent: sequence index = chunk_position * num_agents + agent.

        Tensors are [chunk_length, num_chunks * num_agents, ...]; initial_hidden is [layers, num_chunks * num_agents, hidden].
        """
        advantages = self.normalized_advantages()

        def per_agent(array: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            # [horizon(+1), envs, agents, ...] -> [chunk_length, envs * starts * agents, ...]
            return self._tensor(self._time_major_sequences(array[: self.horizon], extra_axes=1), device, dtype)

        hidden = self.actor_hidden  # [starts, layers, envs, agents, hidden]
        hidden = hidden.transpose(1, 2, 0, 3, 4).reshape(hidden.shape[1], -1, hidden.shape[-1])
        return ActorSequenceBatch(
            vector=per_agent(self.local_vector),
            entities=per_agent(self.local_entities),
            entity_types=per_agent(self.local_entity_types, torch.long),
            entity_mask=per_agent(self.local_entity_mask, torch.bool),
            available_actions=per_agent(self.available_actions, torch.bool),
            actions=per_agent(self.actions, torch.long),
            old_log_probs=per_agent(self.old_log_probs),
            advantages=per_agent(advantages),
            active_mask=per_agent(self.active_mask),
            reset_mask=per_agent(self.reset_mask),
            initial_hidden=self._tensor(hidden, device),
        )

    def critic_sequence_batch(self, device: torch.device) -> CriticSequenceBatch:
        """Critic sequences of every chunk: sequence index = chunk_position.

        Tensors are [chunk_length, num_chunks, ...]; initial_hidden is [layers, num_chunks, hidden]. An environment
        step is active while any of its agents is active.
        """

        def per_env(array: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            # [horizon(+1), envs, ...] -> [chunk_length, envs * starts, ...]
            return self._tensor(self._time_major_sequences(array[: self.horizon], extra_axes=0), device, dtype)

        env_active = np.any(self.active_mask[: self.horizon].astype(bool), axis=-1).astype(np.float32)
        hidden = self.critic_hidden  # [starts, layers, envs, hidden]
        hidden = hidden.transpose(1, 2, 0, 3).reshape(hidden.shape[1], -1, hidden.shape[-1])
        return CriticSequenceBatch(
            vector=per_env(self.global_vector),
            entities=per_env(self.global_entities),
            entity_types=per_env(self.global_entity_types, torch.long),
            entity_mask=per_env(self.global_entity_mask, torch.bool),
            old_values=per_env(self.values),
            returns=per_env(self.returns),
            active_mask=per_env(env_active),
            reset_mask=per_env(self.reset_mask[:, :, 0]),
            initial_hidden=self._tensor(hidden, device),
        )

    def _time_major_sequences(self, array: np.ndarray, extra_axes: int) -> np.ndarray:
        """[horizon, envs, (agents,)*extra_axes, ...] -> [chunk_length, envs * starts * (agents), ...].

        The sequence axis enumerates (env, start, agent) with the agent fastest, matching `chunk_position`.
        """
        num_starts = self.horizon // self.chunk_length
        split = array.reshape(num_starts, self.chunk_length, *array.shape[1:])  # [starts, chunk, envs, (agents,) ...]
        order = (1, 2, 0, *range(3, split.ndim))  # [chunk, envs, starts, (agents,) ...]
        moved = split.transpose(order)
        sequence_axes = 2 + extra_axes  # envs, starts, (agents)
        return np.ascontiguousarray(moved).reshape(self.chunk_length, -1, *moved.shape[1 + sequence_axes :])

    @staticmethod
    def _tensor(array: np.ndarray, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.as_tensor(array, dtype=dtype, device=device)


def select_actor_sequences(batch: ActorSequenceBatch, sequence_indices: torch.Tensor) -> ActorSequenceBatch:
    """Select recurrent sequences (axis 1 of every field, including initial_hidden) in the given order."""
    return ActorSequenceBatch(**{name: value.index_select(1, sequence_indices) for name, value in vars(batch).items()})


def select_critic_sequences(batch: CriticSequenceBatch, sequence_indices: torch.Tensor) -> CriticSequenceBatch:
    """Select recurrent sequences (axis 1 of every field, including initial_hidden) in the given order."""
    return CriticSequenceBatch(**{name: value.index_select(1, sequence_indices) for name, value in vars(batch).items()})
