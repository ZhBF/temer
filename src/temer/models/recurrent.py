import torch
import torch.nn as nn


class MaskedGRU(nn.Module):
    """GRU with per-sample hidden-state resets at episode starts and a LayerNorm on its output.

    Hidden states are [num_layers, batch, hidden_dim]; reset masks are [batch] with 0 = reset (episode start), 1 = keep.
    Weights are orthogonal, biases zero.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers)
        self.output_norm = nn.LayerNorm(hidden_dim)
        for name, parameter in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)

    def forward_step(self, features: torch.Tensor, hidden: torch.Tensor, reset_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """features [batch, input_dim] -> (output [batch, hidden_dim], next hidden)."""
        hidden = hidden * reset_mask.reshape(1, -1, 1).to(hidden.dtype)
        output, next_hidden = self.gru(features.unsqueeze(0), hidden)
        return self.output_norm(output.squeeze(0)), next_hidden

    def forward_sequence(self, features: torch.Tensor, initial_hidden: torch.Tensor, reset_masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Time-major features [time, batch, input_dim] with reset masks [time, batch], one step at a time."""
        outputs = []
        hidden = initial_hidden
        for step in range(features.shape[0]):
            output, hidden = self.forward_step(features[step], hidden, reset_masks[step])
            outputs.append(output)
        return torch.stack(outputs), hidden
