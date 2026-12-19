import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.Informer.models.encoder import Encoder, EncoderLayer, ConvLayer, EncoderStack
from baseline.Informer.models.decoder import Decoder, DecoderLayer
from baseline.Informer.models.attn import FullAttention, ProbAttention, AttentionLayer
from baseline.Informer.models.embed import DataEmbedding
from src.UCformer_blocks import build_physics_decoder


class LCZFiLMBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.time_cross_attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.time_norm = nn.LayerNorm(d_model)

        self.film = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        self.film_norm = nn.LayerNorm(d_model)

        self.spatial_attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.spatial_norm = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, grid_tokens, time_memory, lcz_context, lcz_mask):
        batch_size, seq_len, n_lcz, hidden_dim = grid_tokens.shape

        time_query = grid_tokens.permute(0, 2, 1, 3).reshape(batch_size * n_lcz, seq_len, hidden_dim)
        expanded_memory = (
            time_memory.unsqueeze(1)
            .expand(-1, n_lcz, -1, -1)
            .reshape(batch_size * n_lcz, seq_len, hidden_dim)
        )
        time_out, _ = self.time_cross_attn(
            time_query,
            expanded_memory,
            expanded_memory,
            need_weights=False,
        )
        time_query = self.time_norm(time_query + time_out)
        grid_tokens = time_query.reshape(batch_size, n_lcz, seq_len, hidden_dim).permute(0, 2, 1, 3)

        film_params = self.film(lcz_context)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        gamma = torch.tanh(gamma).unsqueeze(1)
        beta = beta.unsqueeze(1)
        modulated = grid_tokens * (1.0 + gamma) + beta
        grid_tokens = self.film_norm(grid_tokens + modulated)

        spatial_tokens = grid_tokens.reshape(batch_size * seq_len, n_lcz, hidden_dim)
        padding_mask = (~lcz_mask.bool()).unsqueeze(1).expand(-1, seq_len, -1).reshape(batch_size * seq_len, n_lcz)
        spatial_out, _ = self.spatial_attn(
            spatial_tokens,
            spatial_tokens,
            spatial_tokens,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        spatial_tokens = self.spatial_norm(spatial_tokens + spatial_out)
        spatial_tokens = self.ffn_norm(spatial_tokens + self.ffn(spatial_tokens))
        return spatial_tokens.reshape(batch_size, seq_len, n_lcz, hidden_dim)


class LCZTargetHeads(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.t_head = nn.Linear(d_model, 1)
        self.q_head = nn.Linear(d_model, 1)
        self.gap_head = nn.Linear(d_model, 1)

    def forward(self, hidden):
        trunk = self.shared(hidden)
        t_out = self.t_head(trunk)
        q_out = self.q_head(trunk)
        td_gap = F.softplus(self.gap_head(trunk))
        td_out = t_out - td_gap
        return torch.cat((t_out, q_out, td_out), dim=-1)


class LCZIndependentHeads(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.t_head = nn.Linear(d_model, 1)
        self.q_head = nn.Linear(d_model, 1)
        self.td_head = nn.Linear(d_model, 1)

    def forward(self, hidden):
        trunk = self.shared(hidden)
        return torch.cat(
            (
                self.t_head(trunk),
                self.q_head(trunk),
                self.td_head(trunk),
            ),
            dim=-1,
        )


class LCZQueryBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.time_cross_attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.time_norm = nn.LayerNorm(d_model)

        self.spatial_self_attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.spatial_norm = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, grid_tokens, time_memory, lcz_mask):
        batch_size, seq_len, n_lcz, hidden_dim = grid_tokens.shape

        time_query = grid_tokens.permute(0, 2, 1, 3).reshape(batch_size * n_lcz, seq_len, hidden_dim)
        expanded_memory = (
            time_memory.unsqueeze(1)
            .expand(-1, n_lcz, -1, -1)
            .reshape(batch_size * n_lcz, seq_len, hidden_dim)
        )
        time_out, _ = self.time_cross_attn(
            time_query,
            expanded_memory,
            expanded_memory,
            need_weights=False,
        )
        time_query = self.time_norm(time_query + time_out)
        grid_tokens = time_query.reshape(batch_size, n_lcz, seq_len, hidden_dim).permute(0, 2, 1, 3)

        spatial_tokens = grid_tokens.reshape(batch_size * seq_len, n_lcz, hidden_dim)
        padding_mask = (~lcz_mask.bool()).unsqueeze(1).expand(-1, seq_len, -1).reshape(batch_size * seq_len, n_lcz)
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

class Informer(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len, 
                factor=5, d_model=512, n_heads=8, e_layers=3, d_layers=2, d_ff=512, 
                dropout=0.0, attn='prob', embed='fixed', freq='h', activation='gelu', 
                output_attention = False, distil=True, mix=True,
                device=torch.device('cuda:0')):
        super(Informer, self).__init__()
        self.pred_len = out_len
        self.attn = attn
        self.output_attention = output_attention

        # Encoding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)
        # Attention
        Attn = ProbAttention if attn=='prob' else FullAttention
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(Attn(False, factor, attention_dropout=dropout, output_attention=output_attention), 
                                d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            [
                ConvLayer(
                    d_model
                ) for l in range(e_layers-1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # self.end_conv1 = nn.Conv1d(in_channels=label_len+out_len, out_channels=out_len, kernel_size=1, bias=True)
        # self.end_conv2 = nn.Conv1d(in_channels=d_model, out_channels=c_out, kernel_size=1, bias=True)
        self.projection = nn.Linear(d_model, c_out, bias=True)
        
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, 
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)
        dec_out = self.projection(dec_out)
        
        # dec_out = self.end_conv1(dec_out)
        # dec_out = self.end_conv2(dec_out.transpose(2,1)).transpose(1,2)
        if self.output_attention:
            return dec_out[:,-self.pred_len:,:], attns
        else:
            return dec_out[:,-self.pred_len:,:] # [B, L, D]


class InformerStack(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len, 
                factor=5, d_model=512, n_heads=8, e_layers=[3,2,1], d_layers=2, d_ff=512, 
                dropout=0.0, attn='prob', embed='fixed', freq='h', activation='gelu',
                output_attention = False, distil=True, mix=True,
                device=torch.device('cuda:0')):
        super(InformerStack, self).__init__()
        self.pred_len = out_len
        self.attn = attn
        self.output_attention = output_attention

        # Encoding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)
        # Attention
        Attn = ProbAttention if attn=='prob' else FullAttention
        # Encoder

        inp_lens = list(range(len(e_layers))) # [0,1,2,...] you can customize here
        encoders = [
            Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(Attn(False, factor, attention_dropout=dropout, output_attention=output_attention), 
                                    d_model, n_heads, mix=False),
                        d_model,
                        d_ff,
                        dropout=dropout,
                        activation=activation
                    ) for l in range(el)
                ],
                [
                    ConvLayer(
                        d_model
                    ) for l in range(el-1)
                ] if distil else None,
                norm_layer=torch.nn.LayerNorm(d_model)
            ) for el in e_layers]
        self.encoder = EncoderStack(encoders, inp_lens)
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # self.end_conv1 = nn.Conv1d(in_channels=label_len+out_len, out_channels=out_len, kernel_size=1, bias=True)
        # self.end_conv2 = nn.Conv1d(in_channels=d_model, out_channels=c_out, kernel_size=1, bias=True)
        self.projection = nn.Linear(d_model, c_out, bias=True)
        
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, 
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)
        dec_out = self.projection(dec_out)
        
        # dec_out = self.end_conv1(dec_out)
        # dec_out = self.end_conv2(dec_out.transpose(2,1)).transpose(1,2)
        if self.output_attention:
            return dec_out[:,-self.pred_len:,:], attns
        else:
            return dec_out[:,-self.pred_len:,:] # [B, L, D]


class LCZInformerModel(nn.Module):
    def __init__(
        self,
        forcing_dim,
        surface_dim,
        output_dim,
        seq_len,
        factor=5,
        d_model=512,
        n_heads=8,
        e_layers=2,
        d_layers=1,
        d_ff=2048,
        dropout=0.05,
        attn='prob',
        embed='timeF',
        freq='h',
        activation='gelu',
        distil=True,
        mix=True,
        variant='late_fusion',
        lcz_layers=1,
        physics_decoder='independent',
        n_cities=6,
        device=torch.device('cuda:0'),
    ):
        super().__init__()
        Attn = ProbAttention if attn == 'prob' else FullAttention
        self.seq_len = seq_len
        self.time_mark_dim = 4 if freq == 'h' else 5
        self.variant = variant
        self.physics_decoder = physics_decoder
        self.max_lcz_tokens = 10
        self.use_city_token = variant == 'lcz_query_city'

        self.enc_embedding = DataEmbedding(forcing_dim, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(forcing_dim, d_model, embed, freq, dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        Attn(False, factor, attention_dropout=dropout, output_attention=False),
                        d_model,
                        n_heads,
                        mix=False,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            [ConvLayer(d_model) for _ in range(e_layers - 1)] if distil else None,
            norm_layer=nn.LayerNorm(d_model),
        )
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        Attn(True, factor, attention_dropout=dropout, output_attention=False),
                        d_model,
                        n_heads,
                        mix=mix,
                    ),
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                        d_model,
                        n_heads,
                        mix=False,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(d_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.surface_projection = nn.Sequential(
            nn.Linear(surface_dim + 1, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
        )
        self.lcz_context_projection = nn.Sequential(
            nn.Linear(surface_dim + 1, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.grid_init = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lcz_blocks = nn.ModuleList(
            [LCZFiLMBlock(d_model, n_heads, d_ff, dropout) for _ in range(lcz_layers)]
        )
        self.target_heads = LCZTargetHeads(d_model, dropout)
        self.lcz_slot_embed = nn.Embedding(self.max_lcz_tokens, d_model)
        if self.use_city_token:
            self.city_embed = nn.Embedding(n_cities, d_model)
        self.query_init = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.query_blocks = nn.ModuleList(
            [LCZQueryBlock(d_model, n_heads, d_ff, dropout) for _ in range(lcz_layers)]
        )
        if physics_decoder in ("v1", "v2"):
            self.query_output = build_physics_decoder(
                physics_decoder,
                d_model=d_model,
                output_dim=output_dim,
                dropout=dropout,
                n_heads=n_heads,
            )
        else:
            self.query_output = LCZIndependentHeads(d_model, dropout)

    def forward(self, forcing, surface, lcz_frac, lcz_mask, city_idx=None):
        batch_size, seq_len, _ = forcing.shape
        device = forcing.device
        zeros_mark = torch.zeros(batch_size, seq_len, self.time_mark_dim, dtype=forcing.dtype, device=device)

        enc_out = self.enc_embedding(forcing, zeros_mark)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        dec_out = self.dec_embedding(forcing, zeros_mark)
        dec_out = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None)

        surface_input = torch.cat((surface, lcz_frac.unsqueeze(-1)), dim=-1)
        surface_hidden = self.surface_projection(surface_input) * lcz_mask.unsqueeze(-1).float()

        if self.variant == 'late_fusion':
            surface_hidden = surface_hidden.unsqueeze(1).expand(-1, seq_len, -1, -1)
            time_hidden = dec_out.unsqueeze(2).expand(-1, -1, surface_hidden.shape[2], -1)
            fused = torch.cat((time_hidden, surface_hidden), dim=-1)
            output = self.output_head(fused)
            return output * lcz_mask.unsqueeze(1).unsqueeze(-1).float()

        lcz_context = self.lcz_context_projection(surface_input) * lcz_mask.unsqueeze(-1).float()
        n_lcz = surface_hidden.shape[1]

        if self.variant == 'lcz_film':
            time_hidden = dec_out.unsqueeze(2).expand(-1, -1, n_lcz, -1)
            surface_tokens = surface_hidden.unsqueeze(1).expand(-1, seq_len, -1, -1)
            grid_tokens = self.grid_init(torch.cat((time_hidden, surface_tokens), dim=-1))
            for block in self.lcz_blocks:
                grid_tokens = block(grid_tokens, dec_out, lcz_context, lcz_mask)
            output = self.target_heads(grid_tokens)
            return output * lcz_mask.unsqueeze(1).unsqueeze(-1).float()

        if self.variant in ('lcz_query', 'lcz_query_city'):
            slot_ids = torch.arange(n_lcz, device=device)
            slot_tokens = self.lcz_slot_embed(slot_ids).unsqueeze(0).expand(batch_size, -1, -1)
            time_hidden = dec_out.unsqueeze(2).expand(-1, -1, n_lcz, -1)
            query_context = lcz_context + slot_tokens
            if self.use_city_token:
                if city_idx is None:
                    raise ValueError("lcz_query_city requires city_idx [B]")
                city_tokens = self.city_embed(city_idx.to(device=device, dtype=torch.long))
                query_context = query_context + city_tokens.unsqueeze(1)
            query_tokens = query_context.unsqueeze(1).expand(-1, seq_len, -1, -1)
            grid_tokens = self.query_init(torch.cat((time_hidden, surface_hidden.unsqueeze(1).expand(-1, seq_len, -1, -1), query_tokens), dim=-1))
            for block in self.query_blocks:
                grid_tokens = block(grid_tokens, dec_out, lcz_mask)
            output = self.query_output(grid_tokens)
            return output * lcz_mask.unsqueeze(1).unsqueeze(-1).float()

        raise ValueError(f"Unsupported LCZInformerModel variant: {self.variant}")
