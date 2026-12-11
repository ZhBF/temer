"""Decentralized recurrent actor shared by all agents (parameter sharing).

Each agent acts from its own local observation only. All agents use the same network; their recurrent states are
kept separately. Recurrent states are [recurrent_layers, num_envs * num_agents, hidden_dim] (environment-major, agent
minor), the layout of `reshape(num_envs, num_agents, ...)` of the per-agent inputs.
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical

from temer.models.encoders import EntityEncoder, EntityReadout, VectorEncoder, initialize_linear
from temer.models.recurrent import MaskedGRU
from temer.specs import EnvironmentSpec

REPRESENTATIONS = ("vector", "entity")


class RecurrentActor(nn.Module):
    """Local-observation encoder -> GRU -> linear categorical action head (unavailable actions masked).

    vector: MLP on the flat local observation (MAPPO). entity: Transformer over local entity tokens, read out at the
    agent's own token (TEMER). The action head is initialized with orthogonal gain 0.01 (near-uniform initial policy).
    """

    def __init__(self, env_spec: EnvironmentSpec, representation: str, hidden_dim: int, encoder_layers: int, recurrent_layers: int):
        super().__init__()
        if representation not in REPRESENTATIONS:
            raise ValueError(f"unsupported representation: {representation!r}")
        self.representation = representation
        self.num_agents = env_spec.num_agents
        self.hidden_dim = hidden_dim
        self.recurrent_layers = recurrent_layers
        local = env_spec.local
        if representation == "vector":
            self.encoder = VectorEncoder(local.vector_dim, hidden_dim, encoder_layers)
        else:
            self.encoder = EntityEncoder(local.entity_dim, local.entity_type_dims, hidden_dim, encoder_layers, EntityReadout.SELF_TOKEN)
        self.recurrent = MaskedGRU(hidden_dim, hidden_dim, recurrent_layers)
        self.action_head = initialize_linear(nn.Linear(hidden_dim, env_spec.num_actions), gain=0.01)

    def initial_hidden(self, num_envs: int, device: torch.device) -> torch.Tensor:
        """Zero recurrent states [recurrent_layers, num_envs * num_agents, hidden_dim]."""
        return torch.zeros(self.recurrent_layers, num_envs * self.num_agents, self.hidden_dim, device=device)

    def encode(self, vector: torch.Tensor, entities: torch.Tensor, entity_types: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        """Encode local observations with the configured representation; leading axes are kept."""
        if self.representation == "vector":
            return self.encoder(vector)
        return self.encoder(entities, entity_types, entity_mask)

    @staticmethod
    def _masked_distribution(logits: torch.Tensor, available_actions: torch.Tensor) -> Categorical:
        """Mask unavailable actions; an agent without any available action (inactive) gets action 0 as a placeholder."""
        safe_available = available_actions.bool().clone()
        no_available = ~safe_available.any(dim=-1)
        safe_available[..., 0] |= no_available
        logits = logits.masked_fill(~safe_available, torch.finfo(logits.dtype).min)
        return Categorical(logits=logits)

    @torch.no_grad()
    def act(
        self,
        vector: torch.Tensor,
        entities: torch.Tensor,
        entity_types: torch.Tensor,
        entity_mask: torch.Tensor,
        hidden: torch.Tensor,
        reset_mask: torch.Tensor,
        available_actions: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select actions for every agent of every environment.

        Inputs carry leading axes [num_envs, num_agents]; reset_mask is [num_envs, num_agents] (0 = episode start).
        Returns actions and log-probabilities [num_envs, num_agents] and the next hidden state.
        deterministic: most probable action (evaluation); otherwise sampled (training rollouts).
        """
        num_envs, num_agents = vector.shape[:2]
        encoded = self.encode(
            vector.reshape(num_envs * num_agents, *vector.shape[2:]),
            entities.reshape(num_envs * num_agents, *entities.shape[2:]),
            entity_types.reshape(num_envs * num_agents, *entity_types.shape[2:]),
            entity_mask.reshape(num_envs * num_agents, *entity_mask.shape[2:]),
        )
        recurrent_features, next_hidden = self.recurrent.forward_step(encoded, hidden, reset_mask.reshape(-1))
        distribution = self._masked_distribution(self.action_head(recurrent_features), available_actions.reshape(num_envs * num_agents, -1))
        actions = distribution.probs.argmax(dim=-1) if deterministic else distribution.sample()
        log_probs = distribution.log_prob(actions)
        return actions.reshape(num_envs, num_agents), log_probs.reshape(num_envs, num_agents), next_hidden

    def evaluate_sequence(
        self,
        vector: torch.Tensor,
        entities: torch.Tensor,
        entity_types: torch.Tensor,
        entity_mask: torch.Tensor,
        initial_hidden: torch.Tensor,
        reset_masks: torch.Tensor,
        available_actions: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-probabilities and entropies [time, batch] of `actions` along time-major recurrent sequences [time, batch, ...]."""
        time_steps, batch_size = vector.shape[:2]
        encoded = self.encode(
            vector.reshape(time_steps * batch_size, *vector.shape[2:]),
            entities.reshape(time_steps * batch_size, *entities.shape[2:]),
            entity_types.reshape(time_steps * batch_size, *entity_types.shape[2:]),
            entity_mask.reshape(time_steps * batch_size, *entity_mask.shape[2:]),
        ).reshape(time_steps, batch_size, -1)
        recurrent_features, _ = self.recurrent.forward_sequence(encoded, initial_hidden, reset_masks)
        distribution = self._masked_distribution(self.action_head(recurrent_features), available_actions)
        return distribution.log_prob(actions.long()), distribution.entropy()
