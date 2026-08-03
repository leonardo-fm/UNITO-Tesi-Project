import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# LIIF v1 - LOCAL ENSEMBLE (variante di LIIF_model_v1_NO_unfolding)
#
# Unica differenza: il decoder non legge piu' UNA sola cella LR ma le QUATTRO
# celle vicine, e le predizioni vengono mescolate con pesi d'area (bilineare).
#
# Perche': con grid_sample(mode='nearest') tutti i pixel di uscita che cadono
# nella stessa cella LR ricevono lo STESSO vettore di feature e si distinguono
# solo per la coordinata relativa -> la feature vista dal decoder e' costante a
# tratti e al bordo cella la predizione salta. E' il difetto che cresce col
# fattore di upscale. Il local ensemble e' la soluzione standard di LIIF:
# interroga le 4 celle che circondano il punto e pesa ciascuna con l'area del
# rettangolo OPPOSTO (interpolazione bilineare sulle predizioni, non sulle
# feature), rendendo l'uscita continua al passaggio di cella.
#
# Costo: 4 query invece di 1. Le 4 sono impacchettate lungo la dimensione batch
# (il decoder e' fatto di conv 1x1, quindi batchare e' esatto) cosi' i lanci di
# kernel restano gli stessi di prima e non si paga il pavimento launch-bound.
# La memoria sui tensori a piena risoluzione e' invece 4x.
#
# local_ensemble=False riporta al comportamento di LIIF_model_v1_NO_unfolding.
#
# Interfaccia invariata (classe GaussianImplicitUpscaler, dict con "image").
#   forward(x_lr) / forward(x_lr, out_size=(H,W)) / forward(x_lr, scale=s)
# ============================================================================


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


def make_coord(H, W, device):
    """Coordinate dei centri-cella in [-1, 1], shape (2, H, W), ordine (y, x)."""
    y = torch.arange(H, device=device).float()
    x = torch.arange(W, device=device).float()
    y = (2 * y + 1) / H - 1          # centro cella, non bordo
    x = (2 * x + 1) / W - 1
    grid = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0)  # (2, H, W)
    return grid


class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, out_channels=3, hidden_dim=64, upscale_factor=2,
                 final_size=(1080, 1920), mlp_hidden=64, mlp_depth=3,
                 local_ensemble=True, scene_extent=None, scene_center=None, **kwargs):
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = upscale_factor  # solo scale di default se out_size non passato
        self.out_channels = out_channels
        self.local_ensemble = local_ensemble

        # --- Encoder a bassa risoluzione (11 canali come il base) ---
        self.encoder = nn.Sequential(
            nn.Conv2d(11, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock(hidden_dim, dilation=1),
            ResBlock(hidden_dim, dilation=2),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.feat_dim = hidden_dim

        # --- Decoder implicito (MLP 1x1 per-query) ---
        # input: feat (feat_dim, NO unfolding) + rel_coord (2) + cell (2)
        in_dec = self.feat_dim + 2 + 2
        layers = [nn.Conv2d(in_dec, mlp_hidden, kernel_size=1), nn.LeakyReLU(0.2, inplace=True)]
        for _ in range(mlp_depth - 2):
            layers += [nn.Conv2d(mlp_hidden, mlp_hidden, kernel_size=1),
                       nn.LeakyReLU(0.2, inplace=True)]
        layers += [nn.Conv2d(mlp_hidden, out_channels, kernel_size=1)]
        self.decoder = nn.Sequential(*layers)

        # Init: kaiming sul corpo, ultimo layer del decoder a zero (no-op residuo)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def _resolve_out_size(self, H_lr, W_lr, out_size, scale):
        if out_size is not None:
            return int(out_size[0]), int(out_size[1])
        if scale is not None:
            return int(round(H_lr * scale)), int(round(W_lr * scale))
        return int(self.final_size[0]), int(self.final_size[1])

    def encode(self, x_lr):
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

        # 3. Griglia LR grezza
        yy = torch.linspace(-1, 1, H_lr, device=device)
        xx = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(yy, xx, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr], dim=1)
        return self.encoder(inp_lr)

    def forward(self, x_lr, out_size=None, scale=None):
        B, C, H_lr, W_lr = x_lr.shape
        device = x_lr.device
        H_out, W_out = self._resolve_out_size(H_lr, W_lr, out_size, scale)

        # --- Encoder a LR ---
        feat = self.encode(x_lr)                                   # (B, Cf, H_lr, W_lr)

        # Coordinate dei centri-cella LR (per la coord relativa)
        feat_coord = make_coord(H_lr, W_lr, device).unsqueeze(0).repeat(B, 1, 1, 1)  # (B,2,H_lr,W_lr)

        # Coordinate di query a risoluzione di uscita
        q_coord = make_coord(H_out, W_out, device)                 # (2, H_out, W_out)  ordine (y,x)
        # grid_sample vuole (B, H_out, W_out, 2) con ultimo dim (x, y) in [-1,1]
        grid_xy = torch.stack([q_coord[1], q_coord[0]], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
        q_coord_map = q_coord.unsqueeze(0).repeat(B, 1, 1, 1)      # (B, 2, H_out, W_out) ordine (y,x)

        # Cell decoding: dimensione del pixel di uscita in unita' di griglia LR
        cell = torch.empty((B, 2, H_out, W_out), device=device, dtype=x_lr.dtype)
        cell[:, 0] = (2.0 / H_out) * (H_lr / 2.0)
        cell[:, 1] = (2.0 / W_out) * (W_lr / 2.0)

        # Offset delle celle da interrogare: mezza cella LR in unita' [-1,1].
        # Senza local ensemble resta la sola cella che contiene il punto (offset 0).
        if self.local_ensemble:
            hy, hx = 1.0 / H_lr, 1.0 / W_lr
            eps = 1e-6
            # ordine (vy, vx): 0=(-,-) 1=(-,+) 2=(+,-) 3=(+,+) -> l'opposto di k e' 3-k
            shifts = [(-hy + eps, -hx + eps), (-hy + eps, hx + eps),
                      (hy + eps, -hx + eps), (hy + eps, hx + eps)]
        else:
            shifts = [(0.0, 0.0)]
        K = len(shifts)

        # Le K query vengono impacchettate lungo il batch: una sola grid_sample e
        # una sola passata di decoder invece di K (conv 1x1 -> batchare e' esatto).
        grids = []
        for dy, dx in shifts:
            g = grid_xy.clone()
            g[..., 0] = (g[..., 0] + dx).clamp(-1 + 1e-6, 1 - 1e-6)   # x
            g[..., 1] = (g[..., 1] + dy).clamp(-1 + 1e-6, 1 - 1e-6)   # y
            grids.append(g)
        grid_all = torch.cat(grids, dim=0)                             # (K*B, H_out, W_out, 2)

        feat_all = feat.repeat(K, 1, 1, 1)
        coord_all = feat_coord.repeat(K, 1, 1, 1)

        q_feat = F.grid_sample(feat_all, grid_all, mode='nearest',
                               align_corners=False, padding_mode='border')
        q_cell_coord = F.grid_sample(coord_all, grid_all, mode='nearest',
                                     align_corners=False, padding_mode='border')

        # Coordinata relativa (query - centro cella), in unita' di griglia LR
        rel = q_coord_map.repeat(K, 1, 1, 1) - q_cell_coord
        rel = torch.stack([rel[:, 0] * (H_lr / 2.0), rel[:, 1] * (W_lr / 2.0)], dim=1)

        dec_in = torch.cat([q_feat, rel, cell.repeat(K, 1, 1, 1)], dim=1)
        res_all = self.decoder(dec_in)                               # (K*B, 3, H_out, W_out)

        if K == 1:
            res_hr = res_all
        else:
            # Peso di ciascuna cella = area del rettangolo OPPOSTO (bilineare).
            areas = (rel[:, 0:1] * rel[:, 1:2]).abs() + 1e-9         # (K*B, 1, H_out, W_out)
            areas = areas.view(K, B, 1, H_out, W_out)
            weights = areas.flip(0)                                  # l'opposto di k e' 3-k
            weights = weights / weights.sum(dim=0, keepdim=True)
            res_hr = (res_all.view(K, B, -1, H_out, W_out) * weights).sum(dim=0)

        # Base bicubica + residuo
        x_bicubic = F.interpolate(x_lr, size=(H_out, W_out), mode='bicubic', align_corners=True)
        x_final = x_bicubic + res_hr

        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }
