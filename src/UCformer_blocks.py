"""Building blocks for LCZ surface-atmosphere interaction (Physics-Guided UCFormer)."""

from __future__ import annotations

import math

import torch
from torch import nn


class TimePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class FeedForward(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LCZSurfaceAtmosphereBlock(nn.Module):
    """
    Two-stage interaction block aligned with Physics-Guided Urban Surface-Atmosphere paper:
      1) LCZ query reads the 10-class surface parameter bank (Table A3 + PCT_URBAN).
      2) Atmospheric forcing cross-attends to the LCZ-conditioned surface tokens.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_lcz: int = 10,
        ffn_hidden: int = 256,
        dropout: float = 0.1,
        num_lcz_layers: int = 1,
    ):
        super().__init__()
        self.n_lcz = n_lcz
        self.lcz_embed = nn.Embedding(n_lcz, d_model)
        self.frac_proj = nn.Linear(1, d_model)

        self.lcz_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                for _ in range(num_lcz_layers)
            ]
        )
        self.lcz_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_lcz_layers)])
        self.lcz_ffn = nn.ModuleList(
            [FeedForward(d_model, ffn_hidden, dropout) for _ in range(num_lcz_layers)]
        )

        self.sa_cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.sa_norm1 = nn.LayerNorm(d_model)
        self.sa_norm2 = nn.LayerNorm(d_model)
        self.sa_ffn = FeedForward(d_model, ffn_hidden, dropout)

    def _mask_fill(self, lcz_mask: torch.Tensor) -> torch.Tensor:
        return ~lcz_mask.bool()

    def forward(
        self,
        forcing_h: torch.Tensor,
        surface_h: torch.Tensor,
        lcz_frac: torch.Tensor,
        lcz_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = forcing_h.shape[0]
        device = forcing_h.device
        lcz_ids = torch.arange(self.n_lcz, device=device).unsqueeze(0).expand(batch_size, -1)
        queries = self.lcz_embed(lcz_ids) + self.frac_proj(lcz_frac.unsqueeze(-1))

        refined = surface_h + queries
        key_padding_mask = self._mask_fill(lcz_mask)
        for attn, norm, ffn in zip(self.lcz_attn, self.lcz_norm, self.lcz_ffn):
            attn_out, _ = attn(
                queries,
                refined,
                refined,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            refined = norm(refined + attn_out)
            refined = norm(refined + ffn(refined))

        cross_out, _ = self.sa_cross(
            forcing_h,
            refined,
            refined,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        hidden = self.sa_norm1(forcing_h + cross_out)
        hidden = self.sa_norm2(hidden + self.sa_ffn(hidden))
        return hidden, refined


class LCZQueryBlock(nn.Module):
    """Per-LCZ temporal cross-attention + spatial self-attention (LCZ-query fusion)."""

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float):
        super().__init__()
        self.time_cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.time_norm = nn.LayerNorm(d_model)
        self.spatial_self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.spatial_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(
        self, grid_tokens: torch.Tensor, time_memory: torch.Tensor, lcz_mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, n_lcz, hidden_dim = grid_tokens.shape

        time_query = grid_tokens.permute(0, 2, 1, 3).reshape(batch_size * n_lcz, seq_len, hidden_dim)
        expanded_memory = (
            time_memory.unsqueeze(1)
            .expand(-1, n_lcz, -1, -1)
            .reshape(batch_size * n_lcz, seq_len, hidden_dim)
        )
        time_out, _ = self.time_cross_attn(
            time_query, expanded_memory, expanded_memory, need_weights=False
        )
        time_query = self.time_norm(time_query + time_out)
        grid_tokens = time_query.reshape(batch_size, n_lcz, seq_len, hidden_dim).permute(0, 2, 1, 3)

        spatial_tokens = grid_tokens.reshape(batch_size * seq_len, n_lcz, hidden_dim)
        padding_mask = (
            (~lcz_mask.bool()).unsqueeze(1).expand(-1, seq_len, -1).reshape(batch_size * seq_len, n_lcz)
        )
        spatial_out, _ = self.spatial_self_attn(
            spatial_tokens,
            spatial_tokens,
            spatial_tokens,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        spatial_tokens = self.spatial_norm(spatial_tokens + spatial_out)
        spatial_tokens = self.ffn_norm(spatial_tokens + self.ffn(spatial_tokens))
        return spatial_tokens.reshape(batch_size, seq_len, n_lcz, hidden_dim)


class PhysicsGuidedDecoder(nn.Module):
    """Independent heads for T, q, Td (physics-guided decoder v1)."""

    def __init__(self, d_model: int, output_dim: int = 3, dropout: float = 0.1):
        super().__init__()
        if output_dim != 3:
            raise ValueError("PhysicsGuidedDecoder expects output_dim=3 (T, q, Td).")
        self.shared = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_t = nn.Linear(d_model, 1)
        self.head_q = nn.Linear(d_model, 1)
        self.head_td = nn.Linear(d_model, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden: [B, T, L, d_model]
        Returns:
            [B, T, L, 3]
        """
        shared = self.shared(hidden)
        t = self.head_t(shared)
        q = self.head_q(shared)
        td = self.head_td(shared)
        return torch.cat([t, q, td], dim=-1)


class PhysicsGuidedDecoderV2(nn.Module):
    """
    Paper Eq. 10–12: each target variate cross-attends to its physically coupled counterparts.

    - T  reads (q, Td)
    - q  reads (T, Td)
    - Td reads (T, q)

    Training starts from independent v1-style heads; coupled deltas are zero-init residuals.
    """

    # PyTorch SDPA efficient-attention limit on the flattened "batch" dim.
    _MAX_ATTN_BATCH = 65535

    def __init__(
        self,
        d_model: int,
        output_dim: int = 3,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if output_dim != 3:
            raise ValueError("PhysicsGuidedDecoderV2 expects output_dim=3 (T, q, Td).")
        self.input_norm = nn.LayerNorm(d_model)
        self.shared = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_t = nn.Linear(d_model, d_model)
        self.proj_q = nn.Linear(d_model, d_model)
        self.proj_td = nn.Linear(d_model, d_model)

        self.attn_t = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.attn_q = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.attn_td = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        self.pre_norm_t = nn.LayerNorm(d_model)
        self.pre_norm_q = nn.LayerNorm(d_model)
        self.pre_norm_td = nn.LayerNorm(d_model)
        self.post_norm_t = nn.LayerNorm(d_model)
        self.post_norm_q = nn.LayerNorm(d_model)
        self.post_norm_td = nn.LayerNorm(d_model)
        self.coupling_dropout = nn.Dropout(dropout)

        self.base_head_t = nn.Linear(d_model, 1)
        self.base_head_q = nn.Linear(d_model, 1)
        self.base_head_td = nn.Linear(d_model, 1)
        self.delta_head_t = nn.Linear(d_model, 1)
        self.delta_head_q = nn.Linear(d_model, 1)
        self.delta_head_td = nn.Linear(d_model, 1)
        self._init_coupling_weights()

    def _init_coupling_weights(self) -> None:
        for proj in (self.proj_t, self.proj_q, self.proj_td):
            nn.init.xavier_uniform_(proj.weight, gain=0.1)
            nn.init.zeros_(proj.bias)
        for head in (self.delta_head_t, self.delta_head_q, self.delta_head_td):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _coupled_delta(
        query: torch.Tensor,
        context_a: torch.Tensor,
        context_b: torch.Tensor,
        attn: nn.MultiheadAttention,
        pre_norm: nn.LayerNorm,
        post_norm: nn.LayerNorm,
        delta_head: nn.Linear,
        coupling_dropout: nn.Dropout,
        max_attn_batch: int = 65535,
    ) -> torch.Tensor:
        """Cross-attend from one variate query to two coupled context tokens."""
        batch_size, seq_len, n_lcz, hidden_dim = query.shape
        flat = batch_size * seq_len * n_lcz
        q_all = pre_norm(query.reshape(flat, 1, hidden_dim))
        ctx_a = pre_norm(context_a.reshape(flat, 1, hidden_dim))
        ctx_b = pre_norm(context_b.reshape(flat, 1, hidden_dim))
        kv_all = torch.cat([ctx_a, ctx_b], dim=1)

        if flat <= max_attn_batch:
            out, _ = attn(q_all, kv_all, kv_all, need_weights=False)
            out = delta_head(
                coupling_dropout(post_norm(out.squeeze(1)))
            )
            return out.reshape(batch_size, seq_len, n_lcz, 1)

        chunks: list[torch.Tensor] = []
        for start in range(0, flat, max_attn_batch):
            end = min(start + max_attn_batch, flat)
            out, _ = attn(q_all[start:end], kv_all[start:end], kv_all[start:end], need_weights=False)
            chunks.append(coupling_dropout(post_norm(out.squeeze(1))))
        out = delta_head(torch.cat(chunks, dim=0))
        return out.reshape(batch_size, seq_len, n_lcz, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden: [B, T, L, d_model]
        Returns:
            [B, T, L, 3] in order (T, q, Td)
        """
        shared = self.shared(self.input_norm(hidden))
        z_t = self.proj_t(shared)
        z_q = self.proj_q(shared)
        z_td = self.proj_td(shared)

        t = self.base_head_t(shared) + self._coupled_delta(
            z_t, z_q, z_td, self.attn_t, self.pre_norm_t, self.post_norm_t,
            self.delta_head_t, self.coupling_dropout,
        )
        q = self.base_head_q(shared) + self._coupled_delta(
            z_q, z_t, z_td, self.attn_q, self.pre_norm_q, self.post_norm_q,
            self.delta_head_q, self.coupling_dropout,
        )
        td = self.base_head_td(shared) + self._coupled_delta(
            z_td, z_t, z_q, self.attn_td, self.pre_norm_td, self.post_norm_td,
            self.delta_head_td, self.coupling_dropout,
        )
        return torch.cat([t, q, td], dim=-1)


def build_physics_decoder(
    version: str,
    d_model: int,
    output_dim: int,
    dropout: float,
    n_heads: int = 4,
) -> nn.Module:
    if version == "v2":
        return PhysicsGuidedDecoderV2(
            d_model=d_model,
            output_dim=output_dim,
            n_heads=n_heads,
            dropout=dropout,
        )
    if version == "v1":
        return PhysicsGuidedDecoder(d_model=d_model, output_dim=output_dim, dropout=dropout)
    raise ValueError(f"Unsupported physics_decoder={version!r}; use v1 or v2.")
