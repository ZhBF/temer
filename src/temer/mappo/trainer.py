"""Recurrent MAPPO update: clipped policy loss with entropy bonus, clipped Huber value loss on normalized returns."""
from dataclasses import dataclass
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from temer.mappo.storage import ActorSequenceBatch, CriticSequenceBatch, RolloutStorage, select_actor_sequences, select_critic_sequences
from temer.models.actor import RecurrentActor
from temer.models.critic import CentralizedRecurrentCritic

# Adam epsilon of the actor, critic and discriminator optimizers.
ADAM_EPSILON = 1e-5


class ValueNorm(nn.Module):
    """Debiased running mean and variance of value targets (critic outputs are normalized values)."""

    def __init__(self, beta: float = 0.99999, epsilon: float = 1e-5):
        super().__init__()
        self.beta = beta
        self.epsilon = epsilon
        self.register_buffer("running_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("running_mean_square", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("debiasing_term", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        """Update the running moments from a batch of unnormalized returns."""
        if values.numel() == 0:
            return
        values = values.detach().float().to(self.running_mean.device)
        weight = self.beta
        self.running_mean.mul_(weight).add_(values.mean() * (1.0 - weight))
        self.running_mean_square.mul_(weight).add_(values.square().mean() * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 - weight)

    def running_mean_var(self) -> tuple[torch.Tensor, torch.Tensor]:
        debiasing_term = self.debiasing_term.clamp_min(self.epsilon)
        mean = self.running_mean / debiasing_term
        mean_square = self.running_mean_square / debiasing_term
        variance = (mean_square - mean.square()).clamp_min(1e-2)
        return mean, variance

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        mean, variance = self.running_mean_var()
        return (values - mean) / torch.sqrt(variance)

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        mean, variance = self.running_mean_var()
        return values * torch.sqrt(variance) + mean


@dataclass(frozen=True)
class PPOConfig:
    """Recurrent MAPPO hyperparameters (all required; see the configs/ files for the paper's values)."""

    clip_ratio: float
    ppo_epochs: int
    num_mini_batches: int
    chunk_length: int
    entropy_coefficient: float
    value_loss_coefficient: float
    max_grad_norm: float
    huber_delta: float
    actor_learning_rate: float
    critic_learning_rate: float


class RMAPPOTrainer:
    """Optimizes the shared recurrent actor and the centralized recurrent critic."""

    def __init__(self, actor: RecurrentActor, critic: CentralizedRecurrentCritic, config: PPOConfig, device: torch.device):
        self.actor = actor
        self.critic = critic
        self.config = config
        self.device = device
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.actor_learning_rate, eps=ADAM_EPSILON)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_learning_rate, eps=ADAM_EPSILON)
        self.value_norm = ValueNorm().to(device)

    @torch.no_grad()
    def denormalize_values(self, values: np.ndarray) -> np.ndarray:
        """Convert NumPy critic outputs to unnormalized return values."""
        tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        return self.value_norm.denormalize(tensor).detach().cpu().numpy()

    def update(self, storage: RolloutStorage) -> dict[str, float]:
        """Run `ppo_epochs` epochs over the rollout's recurrent chunks, shuffled into `num_mini_batches` minibatches.

        Each minibatch updates the actor on the sequences of all agents of its chunks, then the critic on the team
        sequences of the same chunks. Returns the mean of each logged quantity over all minibatch updates.
        """
        metrics: dict[str, list[torch.Tensor]] = {}
        num_agents = storage.env_spec.num_agents
        actor_batch = storage.actor_sequence_batch(self.device)
        critic_batch = storage.critic_sequence_batch(self.device)
        agent_offsets = torch.arange(num_agents, device=self.device)
        for _ in range(self.config.ppo_epochs):
            for chunks in self._mini_batches(storage.recurrent_chunks()):
                chunk_indices = torch.tensor([storage.chunk_position(chunk) for chunk in chunks], device=self.device)
                actor_indices = (chunk_indices[:, None] * num_agents + agent_offsets[None, :]).reshape(-1)
                self._update_actor(select_actor_sequences(actor_batch, actor_indices), metrics)
                self._update_critic(select_critic_sequences(critic_batch, chunk_indices), metrics)
        return {name: sum(torch.stack(values).cpu().tolist()) / len(values) for name, values in metrics.items()}

    def _update_actor(self, batch: ActorSequenceBatch, metrics: dict[str, list[torch.Tensor]]) -> None:
        """Clipped surrogate objective with entropy bonus, averaged over active-agent samples."""
        log_probs, entropy = self.actor.evaluate_sequence(
            batch.vector,
            batch.entities,
            batch.entity_types,
            batch.entity_mask,
            batch.initial_hidden,
            batch.reset_mask,
            batch.available_actions,
            batch.actions,
        )
        ratio = torch.exp(log_probs - batch.old_log_probs)
        surrogate_1 = ratio * batch.advantages
        surrogate_2 = ratio.clamp(1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio) * batch.advantages
        denominator = batch.active_mask.sum().clamp_min(1.0)
        policy_loss = -(torch.minimum(surrogate_1, surrogate_2) * batch.active_mask).sum() / denominator
        entropy_loss = (entropy * batch.active_mask).sum() / denominator
        loss = policy_loss - self.config.entropy_coefficient * entropy_loss
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
        self.actor_optimizer.step()
        self._record(metrics, "policy_loss", policy_loss)
        self._record(metrics, "entropy", entropy_loss)
        self._record(metrics, "actor_grad_norm", grad_norm)
        self._record(metrics, "importance_ratio", ratio.mean())

    def _update_critic(self, batch: CriticSequenceBatch, metrics: dict[str, list[torch.Tensor]]) -> None:
        """Clipped Huber loss between normalized values and normalized returns, over active environment steps."""
        self.value_norm.update(batch.returns)
        normalized_values = self.critic.evaluate_sequence(
            batch.vector,
            batch.entities,
            batch.entity_types,
            batch.entity_mask,
            batch.initial_hidden,
            batch.reset_mask,
        )
        normalized_returns = self.value_norm.normalize(batch.returns)
        clipped_values = batch.old_values + (normalized_values - batch.old_values).clamp(-self.config.clip_ratio, self.config.clip_ratio)
        original_loss = F.huber_loss(normalized_values, normalized_returns, reduction="none", delta=self.config.huber_delta)
        clipped_loss = F.huber_loss(clipped_values, normalized_returns, reduction="none", delta=self.config.huber_delta)
        denominator = batch.active_mask.sum().clamp_min(1.0)
        value_loss = (torch.maximum(original_loss, clipped_loss) * batch.active_mask).sum() / denominator
        self.critic_optimizer.zero_grad(set_to_none=True)
        (self.config.value_loss_coefficient * value_loss).backward()
        grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
        self.critic_optimizer.step()
        self._record(metrics, "value_loss", value_loss)
        self._record(metrics, "critic_grad_norm", grad_norm)

    def _mini_batches(self, chunks: list) -> list[list]:
        """Shuffle the recurrent chunks (Python `random`, seeded by the CLI) and split them into equal minibatches."""
        if len(chunks) < self.config.num_mini_batches:
            raise ValueError("number of recurrent chunks is smaller than num_mini_batches")
        random.shuffle(chunks)
        mini_batch_size = len(chunks) // self.config.num_mini_batches
        return [chunks[index * mini_batch_size : (index + 1) * mini_batch_size] for index in range(self.config.num_mini_batches)]

    @staticmethod
    def _record(metrics: dict[str, list[torch.Tensor]], name: str, value: torch.Tensor) -> None:
        metrics.setdefault(name, []).append(value.detach())
