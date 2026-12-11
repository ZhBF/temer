"""One training update: rollout -> (TEMER only) discriminator update and guidance reward -> GAE -> MAPPO update.

Centralized training, decentralized execution: the critic and the discriminator read the global state and exist only
during training; the actor acts from local observations.
"""
from dataclasses import dataclass
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from temer.data.episodes import TransitionDataset
from temer.envs.protocol import MultiAgentEnv
from temer.imitation.discriminator import DiscriminatorTrainer
from temer.mappo.storage import RolloutStorage
from temer.mappo.trainer import RMAPPOTrainer
from temer.models.actor import RecurrentActor
from temer.models.critic import CentralizedRecurrentCritic
from temer.tensors import observation_tensors


@dataclass(frozen=True)
class SessionConfig:
    """Rollout, return and guidance settings.

    guidance_alpha: alpha in r_t^i = r_env / reward_scale + alpha * eta_H * m_t^i * r_t^imit (TEMER only).
    discriminator_updates / discriminator_batch_size: discriminator gradient steps per training update and the number
    of demonstration transitions per step (policy transitions are subsampled to the same number).
    """

    rollout_horizon: int
    gamma: float
    gae_lambda: float
    guidance_alpha: float | None = None
    discriminator_updates: int | None = None
    discriminator_batch_size: int | None = None

    def horizon_normalization(self, episode_horizon: int) -> float:
        """eta_H = (1 - gamma) / (1 - gamma^H): bounds the discounted guidance per episode by alpha, independently of H."""
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be between zero and one")
        return (1.0 - self.gamma) / (1.0 - self.gamma**episode_horizon)


class TrainingSession:
    """Coordinates environment rollouts, the optional transition guidance and recurrent MAPPO updates.

    MAPPO: `discriminator` and `demonstrations` are None. TEMER: both are given.
    """

    def __init__(
        self,
        env: MultiAgentEnv,
        actor: RecurrentActor,
        critic: CentralizedRecurrentCritic,
        mappo: RMAPPOTrainer,
        config: SessionConfig,
        device: torch.device,
        seed: int,
        discriminator: DiscriminatorTrainer | None = None,
        demonstrations: TransitionDataset | None = None,
    ):
        if (discriminator is None) != (demonstrations is None):
            raise ValueError("the discriminator and the demonstrations must be provided together")
        if config.rollout_horizon % mappo.config.chunk_length:
            raise ValueError("rollout horizon must be divisible by the MAPPO chunk length")
        self.env = env
        self.actor = actor
        self.critic = critic
        self.mappo = mappo
        self.config = config
        self.device = device
        self.discriminator = discriminator
        self.demonstrations = demonstrations
        self.demonstration_tensors = None if demonstrations is None else materialize_dataset(demonstrations, device)
        self.observation = env.reset(seed)
        self.actor_hidden = actor.initial_hidden(env.num_envs, device)
        self.critic_hidden = critic.initial_hidden(env.num_envs, device)
        self.reset_mask = torch.ones((env.num_envs, env.spec.num_agents), device=device)

    def train_update(self) -> dict[str, float]:
        """Collect one rollout of `rollout_horizon` steps per environment and perform one training update."""
        phase_timer = _PhaseTimer(self.device)
        storage = RolloutStorage(
            self.config.rollout_horizon,
            self.env.num_envs,
            self.env.spec,
            self.actor.hidden_dim,
            self.actor.recurrent_layers,
            self.critic.hidden_dim,
            self.critic.recurrent_layers,
            chunk_length=self.mappo.config.chunk_length,
        )
        storage.set_initial(self.observation, self.actor_hidden, self.critic_hidden)
        episode_returns: list[float] = []
        for _ in range(self.config.rollout_horizon):
            tensors = observation_tensors(self.observation, self.device)
            with torch.no_grad():
                values, next_critic_hidden = self.critic.forward_step(*self._critic_inputs(tensors), self.critic_hidden, self._critic_reset(self.reset_mask))
                actions, log_probs, next_actor_hidden = self.actor.act(
                    tensors["local_vector"],
                    tensors["local_entities"],
                    tensors["local_entity_types"],
                    tensors["local_entity_mask"],
                    self.actor_hidden,
                    self.reset_mask,
                    tensors["available_actions"],
                )
            step = self.env.step(actions.cpu().numpy())
            step.validate(self.env.num_envs, self.env.spec)
            transition_next_observation = step.observation
            done_env = step.terminated | step.truncated
            # V(transition-next observation) is only needed separately when some environment finished: otherwise
            # nothing is reset, and the next step's value prediction uses exactly these inputs (see RolloutStorage).
            bootstrap_values = None
            if np.any(done_env):
                terminal_tensors = observation_tensors(transition_next_observation, self.device)
                with torch.no_grad():
                    no_reset = torch.ones_like(self.reset_mask)
                    bootstrap_values, _ = self.critic.forward_step(*self._critic_inputs(terminal_tensors), next_critic_hidden, self._critic_reset(no_reset))
            next_observation = self.env.reset_done(done_env) if np.any(done_env) else transition_next_observation
            if np.any(done_env):
                self._zero_finished_hidden(next_actor_hidden, next_critic_hidden, done_env)
                episode_returns.extend(float(step.info[index]["episode_return"]) for index in np.flatnonzero(done_env))
            storage.insert(
                next_observation,
                transition_next_observation,
                actions,
                log_probs,
                step.reward,
                step.terminated,
                step.truncated,
                values,
                bootstrap_values,
                next_actor_hidden,
                next_critic_hidden,
            )
            self.observation = next_observation
            self.actor_hidden = next_actor_hidden
            self.critic_hidden = next_critic_hidden
            env_reset_mask = torch.as_tensor(~done_env, device=self.device).float()
            self.reset_mask = env_reset_mask[:, None].expand(-1, self.env.spec.num_agents)

        final_tensors = observation_tensors(self.observation, self.device)
        with torch.no_grad():
            final_values, _ = self.critic.forward_step(*self._critic_inputs(final_tensors), self.critic_hidden, self._critic_reset(self.reset_mask))
        storage.finish(final_values)
        phase_timer.end_phase("rollout")
        metrics: dict[str, float] = {}
        if self.discriminator is None:
            storage.normalize_environment_rewards()
        else:
            metrics.update(self._update_discriminator(storage))
            metrics.update(self._apply_guidance(storage))
            phase_timer.end_phase("discriminator")
        storage.compute_returns(self.config.gamma, self.config.gae_lambda, self.mappo.denormalize_values)
        metrics.update(self.mappo.update(storage))
        phase_timer.end_phase("ppo")
        metrics.update(phase_timer.metrics())
        metrics["environment_reward"] = float(storage.environment_rewards.mean())
        metrics["total_reward"] = float(storage.rewards.mean())
        if episode_returns:
            metrics["episode_return"] = sum(episode_returns) / len(episode_returns)
        return metrics

    def _update_discriminator(self, storage: RolloutStorage) -> dict[str, float]:
        """`discriminator_updates` steps, each on a shuffled demonstration batch and an equal-size random subset of
        this rollout's transitions (including absorbing self-loops)."""
        assert self.discriminator is not None and self.demonstrations is not None
        policy_batch = rollout_transition_batch(storage, self.device, include_absorbing_self_loops=True)
        num_policy_samples = policy_batch["is_absorbing"].shape[0]
        # Shuffled index batches over the demonstration transitions (global torch RNG); tensors are gathered from the
        # device-resident copy made once in __init__.
        loader = DataLoader(
            range(len(self.demonstrations)),
            batch_size=min(self.config.discriminator_batch_size, len(self.demonstrations)),
            shuffle=True,
            drop_last=False,
        )
        metrics = []
        for index, expert_indices in enumerate(loader):
            if index >= self.config.discriminator_updates:
                break
            expert_indices = expert_indices.to(self.device)
            expert_batch = {key: value.index_select(0, expert_indices) for key, value in self.demonstration_tensors.items()}
            sample_count = min(num_policy_samples, expert_batch["is_absorbing"].shape[0])
            indices = torch.randperm(num_policy_samples, device=self.device)[:sample_count]
            sampled_policy = {key: value.index_select(0, indices) for key, value in policy_batch.items()}
            sampled_expert = {key: value[:sample_count] for key, value in expert_batch.items()}
            metrics.append(self.discriminator.update(sampled_policy, sampled_expert))
        if not metrics:
            raise ValueError("the demonstrations yielded no discriminator batch")
        return {key: sum(item[key] for item in metrics) / len(metrics) for key in metrics[0]}

    def _apply_guidance(self, storage: RolloutStorage) -> dict[str, float]:
        """r^imit of every real rollout transition (one per environment step), broadcast to the active agents (m_t^i)."""
        real_batch = rollout_transition_batch(storage, self.device, include_absorbing_self_loops=False)
        flat_rewards = self.discriminator.discriminator.guidance_reward(real_batch)
        horizon, num_envs, num_agents = self.config.rollout_horizon, self.env.num_envs, self.env.spec.num_agents
        guidance_rewards = flat_rewards.reshape(horizon, num_envs, 1).expand(-1, -1, num_agents)
        guidance_rewards = guidance_rewards * torch.as_tensor(storage.active_mask[:-1], device=self.device)
        horizon_scale = self.config.horizon_normalization(self.env.spec.episode_horizon)
        storage.apply_guidance_rewards(guidance_rewards.cpu().numpy(), self.config.guidance_alpha, horizon_scale)
        return {
            "guidance_reward": float(flat_rewards.mean()),
            "guidance_reward_abs_mean": float(flat_rewards.abs().mean()),
            "guidance_reward_std": float(flat_rewards.std(unbiased=False)),
            "horizon_normalization": float(horizon_scale),
        }

    def _critic_inputs(self, tensors: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        return tuple(tensors[f"global_{name}"] for name in ("vector", "entities", "entity_types", "entity_mask"))

    @staticmethod
    def _critic_reset(agent_reset_mask: torch.Tensor) -> torch.Tensor:
        """[envs, agents] reset mask -> [envs] critic reset mask."""
        return agent_reset_mask.all(dim=1).float()

    def _zero_finished_hidden(self, actor_hidden: torch.Tensor, critic_hidden: torch.Tensor, done_env: np.ndarray) -> None:
        """Clear the actor and critic recurrent states of finished environments in place."""
        done_indices = torch.as_tensor(np.flatnonzero(done_env), device=self.device)
        critic_hidden[:, done_indices] = 0.0
        hidden = actor_hidden.reshape(self.actor.recurrent_layers, self.env.num_envs, self.env.spec.num_agents, self.actor.hidden_dim)
        hidden[:, done_indices] = 0.0


class _PhaseTimer:
    """Wall-clock time of the phases of one update (logging only; on CUDA the device is synchronized at phase ends)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.phase_seconds: dict[str, float] = {}
        if self.is_cuda:
            torch.cuda.synchronize(device)
        self.update_start = self.phase_start = time.perf_counter()

    def end_phase(self, name: str) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self.phase_seconds[name] = now - self.phase_start
        self.phase_start = now

    def metrics(self) -> dict[str, float]:
        timings = {f"time_{name}_seconds": seconds for name, seconds in self.phase_seconds.items()}
        timings["time_update_seconds"] = self.phase_start - self.update_start
        return timings


def materialize_dataset(dataset: TransitionDataset, device: torch.device) -> dict[str, torch.Tensor]:
    """Collate every sample once and move it to the device; row i equals dataset[i]."""
    if len(dataset) == 0:
        raise ValueError("cannot materialize an empty dataset")
    collated = default_collate([dataset[index] for index in range(len(dataset))])
    return {key: value.to(device) for key, value in collated.items()}


def rollout_transition_batch(storage: RolloutStorage, device: torch.device, include_absorbing_self_loops: bool) -> dict[str, torch.Tensor]:
    """Global-state transitions of the rollout, flattened over (time, env) in time-major order.

    The successor of a terminated transition is the absorbing state (zero tokens, token 0 valid, next_is_absorbing = 1).
    With `include_absorbing_self_loops`, one absorbing -> absorbing sample per terminated transition is appended
    (discriminator training); the guidance reward is computed without them (one reward per real transition).
    """
    time_steps, num_envs = storage.horizon, storage.num_envs
    entities = storage.global_entities[:-1].reshape(time_steps * num_envs, *storage.global_entities.shape[2:])
    entity_types = storage.global_entity_types[:-1].reshape(time_steps * num_envs, storage.global_entity_types.shape[-1])
    entity_mask = storage.global_entity_mask[:-1].reshape(time_steps * num_envs, storage.global_entity_mask.shape[-1])
    next_entities = storage.transition_next_global_entities.reshape(time_steps * num_envs, *storage.transition_next_global_entities.shape[2:]).copy()
    next_entity_types = storage.transition_next_global_entity_types.reshape(time_steps * num_envs, storage.transition_next_global_entity_types.shape[-1]).copy()
    next_entity_mask = storage.transition_next_global_entity_mask.reshape(time_steps * num_envs, storage.transition_next_global_entity_mask.shape[-1]).copy()
    terminated = storage.terminated.reshape(-1)
    next_absorbing = terminated.copy()
    next_entities[next_absorbing] = 0.0
    next_entity_types[next_absorbing] = 0
    next_entity_mask[next_absorbing] = False
    next_entity_mask[next_absorbing, 0] = True
    absorbing = np.zeros_like(next_absorbing)
    if include_absorbing_self_loops and np.any(terminated):
        count = int(terminated.sum())
        zero_entities = np.zeros((count, *entities.shape[1:]), np.float32)
        zero_entity_types = np.zeros((count, entity_types.shape[-1]), np.int64)
        absorbing_entity_mask = np.zeros((count, entity_mask.shape[-1]), bool)
        absorbing_entity_mask[:, 0] = True
        entities = np.concatenate([entities, zero_entities])
        entity_types = np.concatenate([entity_types, zero_entity_types])
        entity_mask = np.concatenate([entity_mask, absorbing_entity_mask])
        next_entities = np.concatenate([next_entities, zero_entities.copy()])
        next_entity_types = np.concatenate([next_entity_types, zero_entity_types.copy()])
        next_entity_mask = np.concatenate([next_entity_mask, absorbing_entity_mask.copy()])
        absorbing = np.concatenate([absorbing, np.ones(count, bool)])
        next_absorbing = np.concatenate([next_absorbing, np.ones(count, bool)])
    return {
        "state_entities": torch.as_tensor(entities, dtype=torch.float32, device=device),
        "state_entity_types": torch.as_tensor(entity_types, dtype=torch.long, device=device),
        "state_entity_mask": torch.as_tensor(entity_mask, dtype=torch.bool, device=device),
        "next_state_entities": torch.as_tensor(next_entities, dtype=torch.float32, device=device),
        "next_state_entity_types": torch.as_tensor(next_entity_types, dtype=torch.long, device=device),
        "next_state_entity_mask": torch.as_tensor(next_entity_mask, dtype=torch.bool, device=device),
        "is_absorbing": torch.as_tensor(absorbing, dtype=torch.float32, device=device),
        "next_is_absorbing": torch.as_tensor(next_absorbing, dtype=torch.float32, device=device),
    }
