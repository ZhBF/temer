"""Centralized recurrent critic: one team value per environment from the global state (training only)."""
import torch
import torch.nn as nn

from temer.models.encoders import EntityEncoder, EntityReadout, VectorEncoder, initialize_linear
from temer.models.recurrent import MaskedGRU
from temer.specs import EnvironmentSpec


class CentralizedRecurrentCritic(nn.Module):
    """Global-state encoder -> GRU -> linear value head (normalized value, see mappo.trainer.ValueNorm).

    vector: MLP on the flat global state (MAPPO). entity: Transformer over global entity tokens with masked mean
    pooling (TEMER). Recurrent states are [recurrent_layers, num_envs, hidden_dim].
    """

    def __init__(self, env_spec: EnvironmentSpec, representation: str, hidden_dim: int, encoder_layers: int, recurrent_layers: int):
        super().__init__()
        self.representation = representation
        self.hidden_dim = hidden_dim
        self.recurrent_layers = recurrent_layers
        state = env_spec.global_state
        if representation == "vector":
            self.state_encoder = VectorEncoder(state.vector_dim, hidden_dim, encoder_layers)
        elif representation == "entity":
            self.state_encoder = EntityEncoder(state.entity_dim, state.entity_type_dims, hidden_dim, encoder_layers, EntityReadout.MEAN_POOL)
        else:
            raise ValueError(f"unsupported representation: {representation!r}")
        self.recurrent = MaskedGRU(hidden_dim, hidden_dim, recurrent_layers)
        self.value_head = initialize_linear(nn.Linear(hidden_dim, 1))

    def initial_hidden(self, num_envs: int, device: torch.device) -> torch.Tensor:
        """Zero recurrent states [recurrent_layers, num_envs, hidden_dim]."""
        return torch.zeros(self.recurrent_layers, num_envs, self.hidden_dim, device=device)

    def encode_global_state(self, vector: torch.Tensor, entities: torch.Tensor, entity_types: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        """Encode global states with the configured representation; leading axes are kept."""
        if self.representation == "vector":
            return self.state_encoder(vector)
        return self.state_encoder(entities, entity_types, entity_mask)

    def forward_step(
        self,
        vector: torch.Tensor,
        entities: torch.Tensor,
        entity_types: torch.Tensor,
        entity_mask: torch.Tensor,
        hidden: torch.Tensor,
        reset_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One step for every environment: values [num_envs] and the next hidden state (reset_mask [num_envs])."""
        encoded = self.encode_global_state(vector, entities, entity_types, entity_mask)
        recurrent_features, next_hidden = self.recurrent.forward_step(encoded, hidden, reset_mask)
        return self.value_head(recurrent_features).squeeze(-1), next_hidden

    def evaluate_sequence(
        self,
        vector: torch.Tensor,
        entities: torch.Tensor,
        entity_types: torch.Tensor,
        entity_mask: torch.Tensor,
        initial_hidden: torch.Tensor,
        reset_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Values [time, batch] along time-major recurrent sequences [time, batch, ...]."""
        time_steps, batch_size = vector.shape[:2]
        encoded = self.encode_global_state(
            vector.reshape(time_steps * batch_size, *vector.shape[2:]),
            entities.reshape(time_steps * batch_size, *entities.shape[2:]),
            entity_types.reshape(time_steps * batch_size, *entity_types.shape[2:]),
            entity_mask.reshape(time_steps * batch_size, *entity_mask.shape[2:]),
        ).reshape(time_steps, batch_size, self.hidden_dim)
        recurrent_features, _ = self.recurrent.forward_sequence(encoded, initial_hidden, reset_masks)
        return self.value_head(recurrent_features).squeeze(-1)
