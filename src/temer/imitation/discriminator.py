"""Transition discriminator D_psi on joint global-state transitions and its bounded guidance reward.

One centralized discriminator scores a transition xi_t = (s_t, s_{t+1}, absorbing flags) of the global state as
demonstration (label 1) or policy (label 0). Demonstrations contain no actions, and the discriminator never sees
actions of the demonstrator or the learner.

Episode ends follow the absorbing-state treatment of DAC: the successor of a terminal transition is replaced by a
canonical absorbing state (all zeros, flag set), and absorbing self-loops are added as extra samples. Truncated
transitions keep their real successor.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from temer.models.encoders import EntityEncoder, EntityReadout, initialize_linear
from temer.specs import EnvironmentSpec


def guidance_reward_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Bounded, zero-centered guidance reward r^imit = 2 * sigmoid(d_psi) - 1 in (-1, 1); 0 when D is maximally uncertain."""
    return 2.0 * torch.sigmoid(logits) - 1.0


class TransitionDiscriminator(nn.Module):
    """Entity encoder (masked mean pooling, own parameters) applied to s_t and s_{t+1}, then an MLP head.

    head input: [phi(s_t), phi(s_{t+1}), is_absorbing, next_is_absorbing] -> Linear -> Tanh -> LayerNorm -> Linear -> logit.
    """

    def __init__(self, env_spec: EnvironmentSpec, hidden_dim: int, encoder_layers: int):
        super().__init__()
        state = env_spec.global_state
        self.encoder = EntityEncoder(state.entity_dim, state.entity_type_dims, hidden_dim, encoder_layers, EntityReadout.MEAN_POOL)
        self.head = nn.Sequential(
            initialize_linear(nn.Linear(hidden_dim * 2 + 2, hidden_dim)),
            nn.Tanh(),
            nn.LayerNorm(hidden_dim),
            initialize_linear(nn.Linear(hidden_dim, 1)),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Logits [batch] for a transition batch (keys as built by `rollout_transition_batch` / `TransitionDataset`)."""
        state = self.encoder(batch["state_entities"], batch["state_entity_types"], batch["state_entity_mask"])
        next_state = self.encoder(batch["next_state_entities"], batch["next_state_entity_types"], batch["next_state_entity_mask"])
        flags = torch.stack([batch["is_absorbing"], batch["next_is_absorbing"]], dim=-1).to(state.dtype)
        return self.head(torch.cat([state, next_state, flags], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def guidance_reward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """r^imit [batch] of a transition batch."""
        return guidance_reward_from_logits(self.forward(batch))


@dataclass(frozen=True)
class DiscriminatorConfig:
    """Discriminator optimizer settings."""

    learning_rate: float
    max_grad_norm: float


class DiscriminatorTrainer:
    """Balanced binary cross-entropy update of the transition discriminator (demonstration = 1, policy = 0)."""

    def __init__(self, discriminator: TransitionDiscriminator, config: DiscriminatorConfig, adam_epsilon: float):
        self.discriminator = discriminator
        self.config = config
        self.optimizer = torch.optim.Adam(discriminator.parameters(), lr=config.learning_rate, eps=adam_epsilon)

    def update(self, policy_batch: dict[str, torch.Tensor], expert_batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """One gradient step on 0.5 * (BCE(policy, 0) + BCE(demonstration, 1)) on equal-size batches (= L_D / 2)."""
        policy_logits = self.discriminator(policy_batch)
        expert_logits = self.discriminator(expert_batch)
        policy_loss = F.binary_cross_entropy_with_logits(policy_logits, torch.zeros_like(policy_logits))
        expert_loss = F.binary_cross_entropy_with_logits(expert_logits, torch.ones_like(expert_logits))
        loss = 0.5 * (policy_loss + expert_loss)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(
            [parameter for group in self.optimizer.param_groups for parameter in group["params"]], self.config.max_grad_norm
        )
        self.optimizer.step()
        with torch.no_grad():
            accuracy = 0.5 * ((policy_logits < 0).float().mean() + (expert_logits > 0).float().mean())
        return {"discriminator_loss": float(loss.detach()), "discriminator_accuracy": float(accuracy), "discriminator_grad_norm": float(grad_norm)}
