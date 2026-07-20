import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# cnn_model_claude - GaussianImplicitUpscaler
#
# Pensato per il regime "specializzato su singola immagine" (overfit, x4, ~4k it).
# In questo setting conta la capacita' di SINTETIZZARE alta frequenza e fare un
# VERO upscale neurale, non un'interpolazione mascherata. Ingredienti:
#
#   - Side-channels informativi: edges + errore di ricostruzione + Positional
#     Encoding di Fourier sulle coordinate (basi ad alta frequenza, utili per
#     fittare una singola immagine, stile coordinate-network).
#   - Residual Dense Blocks (RDN) con dilatazioni crescenti (receptive field +
#     riuso denso delle feature) e Channel Attention (RCAN) per ricalibrare i canali.
#   - Global Feature Fusion: le uscite di tutti gli RDB confluiscono nella
#     ricostruzione.
#   - Upscale x4 GENUINO tramite due stadi PixelShuffle (la rete fa tutto
#     l'ingrandimento), su base bicubica come residuo, tail zero-init => la rete
#     parte come no-op (bicubica pura) e impara il residuo.
#
# Drop-in come gli altri: stessa classe GaussianImplicitUpscaler, stessa firma
# esterna (forward(x_lr) -> dict con "image"), scambiabile cambiando l'import.
# ============================================================================


class CALayer(nn.Module):
    """Channel Attention (RCAN-style): pesa i canali in base al contesto globale."""
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, max(dim // reduction, 4), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(dim // reduction, 4), dim, kernel_size=1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(self.pool(x))


class ResidualDenseBlock(nn.Module):
    """RDB (RDN): conv a crescita densa + local feature fusion + channel attention + local residual."""
    def __init__(self, dim, growth=32, n_layers=4, dilation=1):
        super().__init__()
        self.layers = nn.ModuleList()
        ch = dim
        for _ in range(n_layers):
            self.layers.append(nn.Sequential(
                nn.Conv2d(ch, growth, kernel_size=3, padding=dilation, dilation=dilation),
                nn.LeakyReLU(0.2, inplace=True)
            ))
            ch += growth
        # Local Feature Fusion: comprime i canali densi di nuovo a dim
        self.lff = nn.Conv2d(ch, dim, kernel_size=1)
        self.ca = CALayer(dim)

    def forward(self, x):
        feats = [x]
        for layer in self.layers:
            out = layer(torch.cat(feats, dim=1))
            feats.append(out)
        fused = self.lff(torch.cat(feats, dim=1))
        return x + self.ca(fused)   # local residual


class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, out_channels=3, hidden_dim=64, upscale_factor=4, final_size=(1080, 1920),
                 num_pos_freqs=6, n_blocks=3, growth=32):
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = upscale_factor

        # Positional encoding di Fourier: frequenze 2^0..2^(L-1) * pi (buffer non allenato)
        self.num_pos_freqs = num_pos_freqs
        freqs = 2.0 ** torch.arange(num_pos_freqs) * torch.pi
        self.register_buffer("pos_freqs", freqs)

        # Canali input: rgb(3) + edges(3) + err(3) + grid grezza(2) + PE(2*2*L)
        in_ch = 3 + 3 + 3 + 2 + (2 * 2 * num_pos_freqs)

        # Head
        self.head = nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1)
        self.head_act = nn.LeakyReLU(0.2, inplace=True)

        # Corpo: RDB con dilatazioni crescenti (1, 2, 3, ...) senza gridding
        self.blocks = nn.ModuleList([
            ResidualDenseBlock(hidden_dim, growth=growth, dilation=(i % 3) + 1)
            for i in range(n_blocks)
        ])

        # Global Feature Fusion
        self.gff = nn.Conv2d(n_blocks * hidden_dim, hidden_dim, kernel_size=1)

        # Upsampler x4 GENUINO: log2(upscale) stadi PixelShuffle x2
        assert (upscale_factor & (upscale_factor - 1)) == 0, "upscale_factor deve essere potenza di 2"
        n_stages = upscale_factor.bit_length() - 1
        up = []
        for _ in range(n_stages):
            up += [
                nn.Conv2d(hidden_dim, hidden_dim * 4, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsampler = nn.Sequential(*up)

        # Tail: ricostruzione del residuo (zero-init => parte come no-op)
        self.tail = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, padding=1)

        # Init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def positional_encoding(self, grid):
        # grid: (B, 2, H, W) in [-1, 1]  ->  (B, 2*2*L, H, W)
        B, _, H, W = grid.shape
        proj = grid.unsqueeze(2) * self.pos_freqs.view(1, 1, -1, 1, 1)  # (B, 2, L, H, W)
        enc = torch.cat([torch.sin(proj), torch.cos(proj)], dim=2)      # (B, 2, 2L, H, W)
        return enc.reshape(B, -1, H, W)

    def forward(self, x_lr):
        B, C, H_lr, W_lr = x_lr.shape
        device = x_lr.device

        # 1. Bordi LR
        gx = torch.abs(x_lr[:, :, :, :-1] - x_lr[:, :, :, 1:])
        gy = torch.abs(x_lr[:, :, :-1, :] - x_lr[:, :, 1:, :])
        edges_lr = F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))

        # 2. Errore LR
        with torch.no_grad():
            x_down_up = F.interpolate(F.interpolate(x_lr, scale_factor=0.5, mode='area'),
                                     size=(H_lr, W_lr), mode='bilinear', align_corners=False)
            err_lr = x_lr - x_down_up

        # 3. Griglia LR + Positional Encoding
        y = torch.linspace(-1, 1, H_lr, device=device)
        x = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)
        pos_enc = self.positional_encoding(grid_lr)

        # 4. Head + corpo RDB + Global Feature Fusion (a bassa risoluzione)
        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr, pos_enc], dim=1)
        feat = self.head_act(self.head(inp_lr))

        x = feat
        block_outs = []
        for block in self.blocks:
            x = block(x)
            block_outs.append(x)
        fused = self.gff(torch.cat(block_outs, dim=1)) + feat   # global residual

        # 5. Upscale neurale x4 (PixelShuffle a stadi) -> residuo HR
        up = self.upsampler(fused)
        res_hr = self.tail(up)
        if res_hr.shape[2:] != self.final_size:
            res_hr = F.interpolate(res_hr, size=self.final_size, mode='bilinear', align_corners=True)

        # 6. Base bicubica + residuo
        x_bicubic = F.interpolate(x_lr, size=self.final_size, mode='bicubic', align_corners=True)
        x_final = x_bicubic + res_hr

        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }
