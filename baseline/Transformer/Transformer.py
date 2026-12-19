import math
import torch
from torch import nn



class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x

class TransformerClimateModel(nn.Module):
    def __init__(self, forcing_dim, surface_dim, output_dim, model_dim, num_heads, num_encoder_layers, feedforward_dim, dropout_rate):
        super(TransformerClimateModel, self).__init__()
        self.model_dim = model_dim
        self.output_dim = output_dim
        self.input_embedding = nn.Linear(forcing_dim, model_dim)
        self.pos_encoder = PositionalEncoding(model_dim)
        self.dropout = nn.Dropout(dropout_rate)
        encoder_layers = nn.TransformerEncoderLayer(d_model=model_dim, nhead=num_heads, dropout=dropout_rate, dim_feedforward=feedforward_dim)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_encoder_layers)
        self.surface_projection = nn.Sequential(
            nn.Linear(surface_dim + 1, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.output_layer = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(model_dim, output_dim),
        )
        
    def forward(self, forcing, surface, lcz_frac, lcz_mask):
        src = forcing.permute(1, 0, 2)
        src = self.input_embedding(src) * math.sqrt(self.model_dim)
        src = self.pos_encoder(src)
        src = self.dropout(src)
        output = self.transformer_encoder(src)
        output = output.permute(1, 0, 2)

        batch, seq_len, hidden_dim = output.shape
        n_lcz = surface.shape[1]
        forcing_hidden = output.unsqueeze(2).expand(-1, -1, n_lcz, -1)
        surface_input = torch.cat((surface, lcz_frac.unsqueeze(-1)), dim=-1)
        surface_hidden = self.surface_projection(surface_input).unsqueeze(1).expand(-1, seq_len, -1, -1)
        fused = torch.cat((forcing_hidden, surface_hidden), dim=-1)
        fused = self.output_layer(fused)
        return fused * lcz_mask.unsqueeze(1).unsqueeze(-1).float()
