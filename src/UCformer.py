"""UCFormer models: LCZ surface-atmosphere blocks and variants."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.UCformer_blocks import (
    LCZQueryBlock,
    LCZSurfaceAtmosphereBlock,
    TimePositionalEncoding,
    build_physics_decoder,
)


class LCZTransformerModel(nn.Module):
    """LCZ-aware urban climate model with multiple fusion variants."""

    def __init__(
        self,
        forcing_dim: int,
        surface_dim: int,
        output_dim: int,
        d_model: int = 128,
        heads: int = 4,
        num_time_layers: int = 2,
        num_lcz_layers: int = 1,
        ffn_hidden: int = 256,
        dropout: float = 0.1,
        variant: str = "cross_attn_v3_pe",
        n_lcz: int = 10,
        n_cities: int = 0,
        use_city_lcz_bias: bool = False,
        use_condition_adapter: bool = False,
        use_city_temporal_moe: bool = False,
        moe_experts: int = 4,
        physics_decoder: str = "v1",
    ):
        super().__init__()
        self.variant = variant
        self.physics_decoder = physics_decoder
        self.output_dim = output_dim
        self.n_lcz = n_lcz
        self.use_city_lcz_bias = use_city_lcz_bias
        self.use_condition_adapter = use_condition_adapter
        self.use_city_temporal_moe = use_city_temporal_moe
        self.use_city_token = use_city_lcz_bias or use_city_temporal_moe
        self.d_model = d_model
        if use_city_lcz_bias or use_city_temporal_moe:
            if n_cities <= 0:
                raise ValueError("n_cities must be positive when city-specific heads are enabled")
        if use_city_lcz_bias:
            self.city_lcz_bias = nn.Embedding(n_cities * n_lcz, output_dim)
            nn.init.zeros_(self.city_lcz_bias.weight)
        if use_condition_adapter:
            self.condition_adapter = nn.Sequential(
                nn.LayerNorm(forcing_dim),
                nn.Linear(forcing_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            nn.init.zeros_(self.condition_adapter[-1].weight)
            nn.init.zeros_(self.condition_adapter[-1].bias)
        if use_city_temporal_moe:
            if moe_experts <= 0:
                raise ValueError("moe_experts must be positive when use_city_temporal_moe=True")
            self.moe_experts = moe_experts
            self.city_moe_gate = nn.Embedding(n_cities, moe_experts)
            nn.init.zeros_(self.city_moe_gate.weight)
            self.city_moe_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_model),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(d_model, output_dim),
                    )
                    for _ in range(moe_experts)
                ]
            )
            for head in self.city_moe_heads:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)

        if variant == "concat_v1":
            self.input_embedding = nn.Linear(forcing_dim, d_model)
            self.pos_encoder = TimePositionalEncoding(d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=heads,
                dim_feedforward=ffn_hidden,
                dropout=dropout,
                batch_first=True,
            )
            self.time_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_time_layers)
            self.surface_projection = nn.Sequential(
                nn.Linear(surface_dim + 1, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.output_layer = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, output_dim),
            )
        elif variant == "lcz_query_pe":
            self.forcing_embed = nn.Linear(forcing_dim, d_model)
            self.pos_encoder = TimePositionalEncoding(d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=heads,
                dim_feedforward=ffn_hidden,
                dropout=dropout,
                batch_first=True,
            )
            self.time_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_time_layers)
            self.surface_projection = nn.Sequential(
                nn.Linear(surface_dim + 1, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
            )
            self.lcz_slot_embed = nn.Embedding(n_lcz, d_model)
            self.query_init = nn.Sequential(
                nn.LayerNorm(d_model * 3),
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.query_blocks = nn.ModuleList(
                [
                    LCZQueryBlock(d_model, heads, ffn_hidden, dropout)
                    for _ in range(num_lcz_layers)
                ]
            )
            self.physics_decoder = build_physics_decoder(
                physics_decoder,
                d_model=d_model,
                output_dim=output_dim,
                dropout=dropout,
                n_heads=heads,
            )
        else:
            self.forcing_embed = nn.Linear(forcing_dim, d_model)
            self.pos_encoder = TimePositionalEncoding(d_model)
            self.surface_embed = nn.Linear(surface_dim, d_model)
            self.lcz_blocks = nn.ModuleList(
                [
                    LCZSurfaceAtmosphereBlock(
                        d_model=d_model,
                        n_heads=heads,
                        n_lcz=n_lcz,
                        ffn_hidden=ffn_hidden,
                        dropout=dropout,
                        num_lcz_layers=num_lcz_layers,
                    )
                    for _ in range(num_time_layers)
                ]
            )
            self.physics_decoder = build_physics_decoder(
                physics_decoder,
                d_model=d_model,
                output_dim=output_dim,
                dropout=dropout,
                n_heads=heads,
            )

    def _apply_mask(self, output: torch.Tensor, lcz_mask: torch.Tensor) -> torch.Tensor:
        return output * lcz_mask.unsqueeze(1).unsqueeze(-1).float()

    def _add_city_lcz_bias(
        self,
        output: torch.Tensor,
        city_idx: torch.Tensor | None,
        lcz_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_city_lcz_bias:
            return output
        if city_idx is None:
            raise ValueError("city_idx is required when use_city_lcz_bias=True")
        device = output.device
        lcz_ids = torch.arange(self.n_lcz, device=device).unsqueeze(0)
        ids = city_idx.to(device).unsqueeze(1) * self.n_lcz + lcz_ids
        bias = self.city_lcz_bias(ids).unsqueeze(1)
        return self._apply_mask(output + bias, lcz_mask)

    def _add_condition_adapter(self, forcing_h: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        if not self.use_condition_adapter:
            return forcing_h
        return forcing_h + self.condition_adapter(forcing)

    def _add_city_temporal_moe(
        self,
        output: torch.Tensor,
        hidden: torch.Tensor,
        city_idx: torch.Tensor | None,
        lcz_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_city_temporal_moe:
            return output
        if city_idx is None:
            raise ValueError("city_idx is required when use_city_temporal_moe=True")
        gates = torch.softmax(self.city_moe_gate(city_idx.to(output.device)), dim=-1)
        expert_outputs = torch.stack([head(hidden) for head in self.city_moe_heads], dim=-1)
        correction = torch.einsum("btloe,be->btlo", expert_outputs, gates)
        return self._apply_mask(output + correction, lcz_mask)

    def _forward_concat_v1(
        self,
        forcing: torch.Tensor,
        surface: torch.Tensor,
        lcz_frac: torch.Tensor,
        lcz_mask: torch.Tensor,
        city_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.input_embedding(forcing) * math.sqrt(self.d_model)
        hidden = self._add_condition_adapter(hidden, forcing)
        hidden = self.pos_encoder(hidden)
        hidden = self.time_encoder(hidden)

        surface_input = torch.cat((surface, lcz_frac.unsqueeze(-1)), dim=-1)
        surface_hidden = self.surface_projection(surface_input).unsqueeze(1).expand(-1, hidden.shape[1], -1, -1)
        fused = torch.cat((hidden.unsqueeze(2).expand(-1, -1, self.n_lcz, -1), surface_hidden), dim=-1)
        output = self._apply_mask(self.output_layer(fused), lcz_mask)
        output = self._add_city_temporal_moe(output, hidden.unsqueeze(2).expand(-1, -1, self.n_lcz, -1), city_idx, lcz_mask)
        return self._add_city_lcz_bias(output, city_idx, lcz_mask)

    def _forward_lcz_query_pe(
        self,
        forcing: torch.Tensor,
        surface: torch.Tensor,
        lcz_frac: torch.Tensor,
        lcz_mask: torch.Tensor,
        city_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        forcing_h = self.forcing_embed(forcing) * math.sqrt(self.d_model)
        forcing_h = self._add_condition_adapter(forcing_h, forcing)
        forcing_h = self.pos_encoder(forcing_h)
        time_memory = self.time_encoder(forcing_h)

        surface_input = torch.cat((surface, lcz_frac.unsqueeze(-1)), dim=-1)
        surface_h = self.surface_projection(surface_input)

        batch_size, seq_len, _ = forcing.shape
        device = forcing.device
        slot_ids = torch.arange(self.n_lcz, device=device)
        slot_tokens = self.lcz_slot_embed(slot_ids).unsqueeze(0).expand(batch_size, -1, -1)
        query_context = surface_h + slot_tokens

        time_hidden = time_memory.unsqueeze(2).expand(-1, -1, self.n_lcz, -1)
        surface_hidden = surface_h.unsqueeze(1).expand(-1, seq_len, -1, -1)
        query_tokens = query_context.unsqueeze(1).expand(-1, seq_len, -1, -1)
        grid_tokens = self.query_init(torch.cat((time_hidden, surface_hidden, query_tokens), dim=-1))

        for block in self.query_blocks:
            grid_tokens = block(grid_tokens, time_memory, lcz_mask)

        output = self.physics_decoder(grid_tokens)
        output = self._apply_mask(output, lcz_mask)
        output = self._add_city_temporal_moe(output, grid_tokens, city_idx, lcz_mask)
        return self._add_city_lcz_bias(output, city_idx, lcz_mask)

    def _forward_cross(
        self,
        forcing: torch.Tensor,
        surface: torch.Tensor,
        lcz_frac: torch.Tensor,
        lcz_mask: torch.Tensor,
        city_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        forcing_h = self.forcing_embed(forcing)
        forcing_h = self._add_condition_adapter(forcing_h, forcing)
        if self.variant.endswith("_pe"):
            forcing_h = self.pos_encoder(forcing_h)
        surface_h = self.surface_embed(surface)

        hidden = forcing_h
        refined = surface_h
        for block in self.lcz_blocks:
            hidden, refined = block(hidden, refined, lcz_frac, lcz_mask)
        per_lcz = hidden.unsqueeze(2) + refined.unsqueeze(1)
        output = self.physics_decoder(per_lcz)
        output = self._apply_mask(output, lcz_mask)
        output = self._add_city_temporal_moe(output, per_lcz, city_idx, lcz_mask)
        return self._add_city_lcz_bias(output, city_idx, lcz_mask)

    def forward(
        self,
        forcing: torch.Tensor,
        surface: torch.Tensor,
        lcz_frac: torch.Tensor,
        lcz_mask: torch.Tensor,
        city_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            forcing: [B, T, F]
            surface: [B, L, S]
            lcz_frac: [B, L]
            lcz_mask: [B, L] bool
        Returns:
            predictions: [B, T, L, C]
        """
        if self.variant == "concat_v1":
            return self._forward_concat_v1(forcing, surface, lcz_frac, lcz_mask, city_idx=city_idx)
        if self.variant == "lcz_query_pe":
            return self._forward_lcz_query_pe(forcing, surface, lcz_frac, lcz_mask, city_idx=city_idx)
        return self._forward_cross(forcing, surface, lcz_frac, lcz_mask, city_idx=city_idx)
