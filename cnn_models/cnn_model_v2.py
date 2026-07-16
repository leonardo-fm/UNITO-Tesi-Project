import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# v1 + PE + DIL + GFF  (tutte le modifiche insieme)
#   - PE : Fourier positional encoding sulle coordinate
#   - DIL: ResBlock con dilatazioni (1, 2) per il receptive field
#   - GFF: fusione globale delle uscite dei blocchi (concat + 1x1)
# ============================================================================

# Blocco residuo con conv dilatate (padding=dilation per preservare la dimensione)
class ResBlock(nn.Module):
    def __init__(self, dim, dilation=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation)
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)
    def forward(self, x):
        return self.act(x + self.conv(x))


class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, out_channels=3, hidden_dim=64, upscale_factor=2, final_size=(1080, 1920),
                 num_pos_freqs=6):
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = upscale_factor

        # PE: frequenze 2^0..2^(L-1) * pi (buffer non allenato)
        self.num_pos_freqs = num_pos_freqs
        freqs = 2.0 ** torch.arange(num_pos_freqs) * torch.pi
        self.register_buffer("pos_freqs", freqs)

        # Canali input: rgb(3) + edges(3) + err(3) + grid grezza(2) + PE(2*2*L)
        in_ch = 3 + 3 + 3 + 2 + (2 * 2 * num_pos_freqs)

        # Conv d'ingresso (head)
        self.head = nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1)
        self.head_act = nn.LeakyReLU(0.2, inplace=True)

        # Corpo: ResBlock dilatati (1, 2), separati per la Global Feature Fusion
        self.blocks = nn.ModuleList([
            ResBlock(hidden_dim, dilation=1),
            ResBlock(hidden_dim, dilation=2),
        ])

        # Global Feature Fusion: concat delle uscite dei blocchi -> 1x1
        self.gff = nn.Conv2d(len(self.blocks) * hidden_dim, hidden_dim, kernel_size=1)

        # Layer finale
        self.tail = nn.Conv2d(hidden_dim, out_channels * (self.upscale_factor ** 2),
                              kernel_size=3, padding=1)

        self.pixel_shuffle = nn.PixelShuffle(self.upscale_factor)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2)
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

        # 3. Griglia LR (coordinate grezze)
        y = torch.linspace(-1, 1, H_lr, device=device)
        x = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # 3b. Positional encoding di Fourier
        pos_enc = self.positional_encoding(grid_lr)

        # 4. Processamento a bassa risoluzione + Global Feature Fusion
        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr, pos_enc], dim=1)
        feat = self.head_act(self.head(inp_lr))

        x = feat
        block_outs = []
        for block in self.blocks:
            x = block(x)
            block_outs.append(x)

        fused = self.gff(torch.cat(block_outs, dim=1)) + feat
        res_features = self.tail(fused)

        # 5. Upscale neurale (PixelShuffle)
        res_hr = self.pixel_shuffle(res_features)
        if res_hr.shape[2:] != self.final_size:
            res_hr = F.interpolate(res_hr, size=self.final_size, mode='bilinear', align_corners=True)

        # 6. Base bicubica + residuo
        x_bicubic = F.interpolate(x_lr, size=self.final_size, mode='bicubic', align_corners=True)
        x_final = x_bicubic + res_hr

        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }
