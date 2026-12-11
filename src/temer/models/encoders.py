"""Vector (MLP) and entity (Transformer) encoders shared by the actor, the critic and the transition discriminator.

The actor, critic and discriminator each own a separate encoder instance (no parameter sharing).
"""
from enum import Enum

import torch
import torch.nn as nn

# Attention heads of every entity Transformer (the encoder width must be divisible by it).
ENTITY_NUM_HEADS = 4


class EntityReadout(str, Enum):
    """How contextualized entity tokens become one fixed-size feature.

    MEAN_POOL: masked mean over valid tokens (critic and discriminator: permutation-invariant global state features).
    SELF_TOKEN: output of token 0, the agent's own token (actor: keeps the identity of the controlled agent).
    """

    MEAN_POOL = "mean_pool"
    SELF_TOKEN = "self_token"


def initialize_linear(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    """Orthogonal weights with the given gain and zero bias."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class VectorEncoder(nn.Module):
    """Encodes flat vectors: input LayerNorm, then (num_layers + 1) blocks of Linear -> ReLU -> LayerNorm.

    One input layer followed by `num_layers` hidden layers, the convention of the official MAPPO MLP base.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        if min(input_dim, hidden_dim) <= 0 or num_layers < 0:
            raise ValueError("vector encoder dimensions must be positive")
        self.output_dim = hidden_dim
        self.input_norm = nn.LayerNorm(input_dim)
        layers: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(num_layers + 1):
            layers.extend(
                [
                    initialize_linear(nn.Linear(current_dim, hidden_dim), gain=nn.init.calculate_gain("relu")),
                    nn.ReLU(),
                    nn.LayerNorm(hidden_dim),
                ]
            )
            current_dim = hidden_dim
        self.network = nn.Sequential(*layers)

    def forward(self, vector: torch.Tensor) -> torch.Tensor:
        """[..., input_dim] -> [..., hidden_dim]."""
        return self.network(self.input_norm(vector))


class EntityEncoder(nn.Module):
    """Encodes masked sets of typed entity tokens with a Transformer without positional encodings.

    Type-specific linear projections map each token's used features (`entity_type_dims[type]`) to the common width;
    the projections of all types are summed with type masks, so masked tokens are zero. Pre-norm Transformer layers
    (GELU, feed-forward width 2 * hidden_dim, no dropout) model interactions among valid tokens; the readout gives one
    feature per sample, followed by a LayerNorm. Samples without any valid token (inactive agents) encode to zeros.
    """

    def __init__(self, entity_dim: int, entity_type_dims: tuple[int, ...], hidden_dim: int, num_layers: int, readout: EntityReadout):
        super().__init__()
        if hidden_dim % ENTITY_NUM_HEADS:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by {ENTITY_NUM_HEADS} attention heads")
        if not entity_type_dims or any(dim <= 0 or dim > entity_dim for dim in entity_type_dims):
            raise ValueError(f"invalid entity type dimensions: {entity_type_dims}")
        self.readout = readout
        self.output_dim = hidden_dim
        self.entity_type_dims = entity_type_dims
        self.input_projections = nn.ModuleList([initialize_linear(nn.Linear(type_dim, hidden_dim)) for type_dim in entity_type_dims])
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=ENTITY_NUM_HEADS,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, entities: torch.Tensor, entity_types: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        """entities [..., num_entities, entity_dim], entity_types / entity_mask [..., num_entities] -> [..., hidden_dim]."""
        if entity_mask.shape != entities.shape[:-1]:
            raise ValueError(f"entity mask shape {entity_mask.shape} does not match {entities.shape}")
        if entity_types.shape != entities.shape[:-1]:
            raise ValueError(f"entity types shape {entity_types.shape} does not match {entities.shape}")
        leading_shape = entities.shape[:-2]
        num_entities, entity_dim = entities.shape[-2:]
        flat_entities = entities.reshape(-1, num_entities, entity_dim)
        flat_types = entity_types.reshape(-1, num_entities).long()
        flat_mask = entity_mask.reshape(-1, num_entities).bool()
        valid_types = flat_types[flat_mask]
        if torch.any((valid_types < 0) | (valid_types >= len(self.entity_type_dims))):
            raise ValueError("entity_types contains an unsupported type id")
        has_entity = flat_mask.any(dim=-1)
        safe_mask = flat_mask.clone()
        if torch.any(~has_entity):
            # Inactive agents expose no local entities. Their samples are masked out of every loss, but the recurrent
            # network still needs a finite dummy encoding, so one (zero) token is attended to.
            safe_mask[~has_entity, 0] = True
        encoded = entities.new_zeros(flat_entities.shape[0], num_entities, self.output_dim)
        for type_id, (type_dim, projection) in enumerate(zip(self.entity_type_dims, self.input_projections)):
            selected = flat_mask & (flat_types == type_id)
            encoded = encoded + projection(flat_entities[..., :type_dim]) * selected.unsqueeze(-1)
        padding_mask = ~safe_mask
        if self.readout is EntityReadout.MEAN_POOL:
            encoded = self.transformer(encoded, src_key_padding_mask=padding_mask)
            weights = safe_mask.to(encoded.dtype).unsqueeze(-1)
            features = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        elif self.readout is EntityReadout.SELF_TOKEN:
            if torch.any(has_entity & ~flat_mask[:, 0]):
                raise ValueError("self_token readout requires entity_mask[..., 0] to be valid for every active sample")
            features = self._self_token_output(encoded, padding_mask)
        else:
            raise ValueError(f"unsupported entity readout: {self.readout!r}")
        features = self.output_norm(features)
        features = features * has_entity.to(features.dtype).unsqueeze(-1)
        return features.reshape(*leading_shape, self.output_dim)

    def _self_token_output(self, tokens: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """Final-layer output of token 0, without computing the unused outputs of the other tokens in the last layer.

        Mathematically equal to `self.transformer(tokens, src_key_padding_mask=padding_mask)[:, 0]`: all layers but the
        last are applied to every token (later layers attend to their outputs); in the last pre-norm layer only token 0
        is the attention query, while keys and values still come from all tokens. Agrees with the full computation up
        to floating-point rounding (different kernels), not bitwise; the paper's runs used this path.

        tokens: [batch, num_entities, hidden_dim]; padding_mask: [batch, num_entities], True = ignored token.
        Returns [batch, hidden_dim].
        """
        *earlier_layers, last_layer = self.transformer.layers
        for layer in earlier_layers:
            tokens = layer(tokens, src_key_padding_mask=padding_mask)
        normalized = last_layer.norm1(tokens)
        attended = last_layer.self_attn(normalized[:, :1], normalized, normalized, key_padding_mask=padding_mask, need_weights=False)[0]
        self_token = tokens[:, :1] + last_layer.dropout1(attended)
        self_token = self_token + last_layer._ff_block(last_layer.norm2(self_token))
        return self_token[:, 0]
