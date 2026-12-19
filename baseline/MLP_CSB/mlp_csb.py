import torch
from torch import nn

class MLPModel(nn.Module):
    def __init__(self, forcing_dim, surface_dim, output_dim=3, hidden_dim=192, negative_slope=0.01):
        super(MLPModel, self).__init__()
        self.output_dim = output_dim

        self.activation = nn.LeakyReLU(negative_slope=negative_slope)
        input_dim = forcing_dim + surface_dim + 1
        self.hidden_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            self.activation,
            nn.Linear(hidden_dim, 160),
            self.activation,
            nn.Linear(160, 128),
            self.activation,
            nn.Linear(128, 160),
            self.activation,
            nn.Linear(160, 160),
            self.activation,
            nn.Linear(160, 32),
            self.activation
        )
        self.output_layer = nn.Linear(32, output_dim)

    def forward(self, forcing, surface, lcz_frac, lcz_mask):
        batch, seq_len, _ = forcing.shape
        n_lcz = surface.shape[1]
        forcing_expanded = forcing.unsqueeze(2).expand(-1, -1, n_lcz, -1)
        surface_input = torch.cat((surface, lcz_frac.unsqueeze(-1)), dim=-1)
        surface_expanded = surface_input.unsqueeze(1).expand(-1, seq_len, -1, -1)
        fused = torch.cat((forcing_expanded, surface_expanded), dim=-1)
        fused = self.hidden_layers(fused)
        output = self.output_layer(fused)
        return output * lcz_mask.unsqueeze(1).unsqueeze(-1).float()