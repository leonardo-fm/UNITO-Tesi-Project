import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# LIIF v1 - LTE / Fourier features (variante di LIIF_model_v1_NO_unfolding)
#
# Problema attaccato: nel decoder attuale la coordinata relativa `rel` entra
# GREZZA in una MLP. Una MLP su coordinate grezze ha spectral bias (lo stesso
# problema di NeRF senza positional encoding): dentro la cella LR puo' produrre
# solo variazioni a bassa frequenza, quindi il dettaglio fine non e' proprio
# rappresentabile, indipendentemente dalla capacita'.
#
# Soluzione (Local Texture Estimator, Lee & Jin CVPR22): dalla feature LR si
# stimano AMPIEZZA e FREQUENZA locali (due conv 3x3 a LR), dalla cell si stima
# la FASE; alla query si costruisce una base di Fourier
#     A * [cos(pi*(F·rel + P)), sin(pi*(F·rel + P))]
# che diventa l'ingresso del decoder. Le frequenze sono PREDETTE dal contenuto,
# non fissate a priori come in un positional encoding classico.
#
# use_feat=True (default): base di Fourier AGGIUNTA agli ingressi attuali
#   [feat, rel, cell] -> cambio a variabile singola rispetto al modello in uso.
# use_feat=False: LTE fedele, il decoder vede solo A*[cos, sin].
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
                 lte_dim=64, use_feat=True,
                 scene_extent=None, scene_center=None, **kwargs):
        super().__init__()
        assert lte_dim % 2 == 0, "lte_dim deve essere pari (meta' cos, meta' sin)"
        self.final_size = final_size
        self.upscale_factor = upscale_factor  # solo scale di default se out_size non passato
        self.out_channels = out_channels
        self.use_feat = use_feat
        self.lte_dim = lte_dim

        # --- Encoder a bassa risoluzione (11 canali come il base) ---
        self.encoder = nn.Sequential(
            nn.Conv2d(11, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock(hidden_dim, dilation=1),
            ResBlock(hidden_dim, dilation=2),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.feat_dim = hidden_dim

        # --- Local Texture Estimator: ampiezza, frequenza (a LR), fase (dalla cell) ---
        self.coef = nn.Conv2d(hidden_dim, lte_dim, kernel_size=3, padding=1)
        self.freq = nn.Conv2d(hidden_dim, lte_dim, kernel_size=3, padding=1)
        self.phase = nn.Conv2d(2, lte_dim // 2, kernel_size=1, bias=False)

        # --- Decoder implicito (MLP 1x1 per-query) ---
        in_dec = lte_dim + ((self.feat_dim + 2 + 2) if use_feat else 0)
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

        # --- Encoder a LR + stima di ampiezza/frequenza locali (tutto a LR) ---
        feat = self.encode(x_lr)                                   # (B, Cf, H_lr, W_lr)
        coef_lr = self.coef(feat)                                  # (B, lte_dim, H_lr, W_lr)
        freq_lr = self.freq(feat)                                  # (B, lte_dim, H_lr, W_lr)

        # Coordinate dei centri-cella LR (per la coord relativa)
        feat_coord = make_coord(H_lr, W_lr, device).unsqueeze(0).repeat(B, 1, 1, 1)  # (B,2,H_lr,W_lr)

        # Coordinate di query a risoluzione di uscita
        q_coord = make_coord(H_out, W_out, device)                 # (2, H_out, W_out)  ordine (y,x)
        # grid_sample vuole (B, H_out, W_out, 2) con ultimo dim (x, y) in [-1,1]
        grid_xy = torch.stack([q_coord[1], q_coord[0]], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)

        sampled = F.grid_sample(torch.cat([coef_lr, freq_lr, feat_coord] +
                                          ([feat] if self.use_feat else []), dim=1),
                                grid_xy, mode='nearest',
                                align_corners=False, padding_mode='border')
        q_coef = sampled[:, :self.lte_dim]
        q_freq = sampled[:, self.lte_dim:2 * self.lte_dim]
        q_cell_coord = sampled[:, 2 * self.lte_dim:2 * self.lte_dim + 2]
        q_feat = sampled[:, 2 * self.lte_dim + 2:] if self.use_feat else None

        # Coordinata relativa (query - centro cella), in unita' di griglia LR
        rel = q_coord.unsqueeze(0).repeat(B, 1, 1, 1) - q_cell_coord
        rel = torch.stack([rel[:, 0] * (H_lr / 2.0), rel[:, 1] * (W_lr / 2.0)], dim=1)

        # Cell decoding: dimensione del pixel di uscita in unita' di griglia LR.
        # E' costante su tutta l'immagine, quindi la fase si calcola su un 1x1 e si propaga.
        cell_vec = torch.tensor([[(2.0 / H_out) * (H_lr / 2.0)],
                                 [(2.0 / W_out) * (W_lr / 2.0)]],
                                device=device, dtype=x_lr.dtype).view(1, 2, 1, 1).repeat(B, 1, 1, 1)
        phase = self.phase(cell_vec)                               # (B, lte_dim/2, 1, 1)

        # Base di Fourier: A * [cos(pi*(F·rel + P)), sin(pi*(F·rel + P))]
        # I canali di freq sono a coppie (componente y, componente x) per ogni frequenza.
        fr = q_freq.view(B, self.lte_dim // 2, 2, H_out, W_out)
        proj = (fr * rel.unsqueeze(1)).sum(dim=2) + phase          # (B, lte_dim/2, H_out, W_out)
        basis = torch.cat([torch.cos(math.pi * proj), torch.sin(math.pi * proj)], dim=1)
        lte_in = q_coef * basis                                    # (B, lte_dim, H_out, W_out)

        if self.use_feat:
            cell_map = cell_vec.expand(B, 2, H_out, W_out)
            dec_in = torch.cat([q_feat, rel, cell_map, lte_in], dim=1)
        else:
            dec_in = lte_in
        res_hr = self.decoder(dec_in)                              # (B, 3, H_out, W_out)

        # Base bicubica + residuo
        x_bicubic = F.interpolate(x_lr, size=(H_out, W_out), mode='bicubic', align_corners=True)
        x_final = x_bicubic + res_hr

        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }
