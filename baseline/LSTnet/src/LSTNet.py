import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTNetBackbone(nn.Module):
    def __init__(self, window, feature_dim, hid_cnn, hid_rnn, cnn_kernel, dropout):
        super().__init__()
        self.window = window
        self.feature_dim = feature_dim
        self.hid_cnn = hid_cnn
        self.hid_rnn = hid_rnn
        self.cnn_kernel = cnn_kernel
        self.conv1 = nn.Conv2d(1, hid_cnn, kernel_size=(cnn_kernel, feature_dim))
        self.gru = nn.GRU(hid_cnn, hid_rnn)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, time, feature_dim]
        c = x.view(-1, 1, self.window, self.feature_dim)
        pad_left = (self.cnn_kernel - 1) // 2
        pad_right = self.cnn_kernel - 1 - pad_left
        c = F.pad(c, (0, 0, pad_left, pad_right))
        c = torch.relu(self.conv1(c))
        c = self.dropout(c)
        c = torch.squeeze(c, 3)
        r = c.permute(2, 0, 1).contiguous()
        output, _ = self.gru(r)
        output = self.dropout(output)
        return output.permute(1, 0, 2)


class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        feature_dim = getattr(args, "m", 30)
        output_dim = getattr(args, "output_dim", 3)
        self.backbone = LSTNetBackbone(
            window=args.window,
            feature_dim=feature_dim,
            hid_cnn=args.hidCNN,
            hid_rnn=args.hidRNN,
            cnn_kernel=args.CNN_kernel,
            dropout=args.dropout,
        )
        self.linear1 = nn.Linear(args.hidRNN, output_dim)

    def forward(self, x):
        output = self.backbone(x)
        return self.linear1(output)


class LCZLSTNetModel(nn.Module):
    def __init__(
        self,
        forcing_dim,
        surface_dim,
        output_dim,
        window,
        hid_cnn,
        hid_rnn,
        cnn_kernel,
        dropout,
    ):
        super().__init__()
        self.time_backbone = LSTNetBackbone(
            window=window,
            feature_dim=forcing_dim,
            hid_cnn=hid_cnn,
            hid_rnn=hid_rnn,
            cnn_kernel=cnn_kernel,
            dropout=dropout,
        )
        self.surface_projection = nn.Sequential(
            nn.Linear(surface_dim + 1, hid_rnn),
            nn.GELU(),
            nn.LayerNorm(hid_rnn),
            nn.Linear(hid_rnn, hid_rnn),
            nn.GELU(),
        )
        self.output_head = nn.Sequential(
            nn.LayerNorm(hid_rnn * 2),
            nn.Linear(hid_rnn * 2, hid_rnn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_rnn, output_dim),
        )

    def forward(self, forcing, surface, lcz_frac, lcz_mask):
        time_hidden = self.time_backbone(forcing)
        surface_input = torch.cat((surface, lcz_frac.unsqueeze(-1)), dim=-1)
        surface_hidden = self.surface_projection(surface_input) * lcz_mask.unsqueeze(-1).float()

        batch, seq_len, hidden_dim = time_hidden.shape
        n_lcz = surface_hidden.shape[1]
        time_hidden = time_hidden.unsqueeze(2).expand(-1, -1, n_lcz, -1)
        surface_hidden = surface_hidden.unsqueeze(1).expand(-1, seq_len, -1, -1)
        fused = torch.cat((time_hidden, surface_hidden), dim=-1)
        output = self.output_head(fused)
        return output * lcz_mask.unsqueeze(1).unsqueeze(-1).float()
