import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# LIIF v2 + VE (View Encoding) + PE (Positional Encoding 3D)
#
# Base: LIIF_model_v2 (no unfolding, decoder implicito feat+rel+cell).
# Aggiunge due segnali di geometria, con ruoli diversi (non sono la stessa cosa):
#
#   PE (posizione)  -> unprojection di invdepth+camera in XYZ mondo, iniettata
#                      nell'ENCODER a risoluzione LR (come cnn_model_v3): stesso
#                      punto di superficie = stesso codice da ogni camera, la
#                      feature diventa memorizzazione per-scena. Richiede depth,
#                      quindi vive solo a risoluzione LR (quella del render).
#   VE (direzione)  -> raggio camera->pixel in coordinate mondo (NON richiede
#                      depth, solo intrinseci/estrinseci), calcolato DIRETTAMENTE
#                      alla risoluzione di query HR e dato in pasto al decoder
#                      implicito accanto a rel/cell. E' l'analogo della view
#                      direction di NeRF: condiziona il residuo sull'angolo di
#                      vista, non sul contenuto locale.
#
# Entrambi sono opzionali: senza invdepth/camera i due rami sono azzerati e il
# modello degrada a LIIF_model_v2 (A/B pulito).
#
# Contratto esterno: forward(x_lr, out_size=None, scale=None, invdepth=None,
# camera=None, view_dirs=None) -> dict con chiave "image".
# `view_dirs` esterni (es. cache in train.py) hanno priorita' sul calcolo
# interno; altrimenti il modello si arrangia con una cache locale per camera.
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
    y = (2 * y + 1) / H - 1
    x = (2 * x + 1) / W - 1
    grid = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0)
    return grid


class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, out_channels=3, hidden_dim=64, upscale_factor=2,
                 final_size=(1080, 1920), mlp_hidden=64, mlp_depth=3,
                 num_pos_freqs=4, num_view_freqs=4,
                 scene_extent=1.0, scene_center=(0.0, 0.0, 0.0), **kwargs):
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = upscale_factor
        self.out_channels = out_channels

        # --- PE 3D (posizione, ramo encoder, richiede depth) ---
        self.num_pos_freqs = num_pos_freqs
        self.register_buffer("pos_freqs", 2.0 ** torch.arange(num_pos_freqs) * torch.pi)

        # --- VE (direzione di vista, ramo decoder, non richiede depth) ---
        self.num_view_freqs = num_view_freqs
        self.register_buffer("view_freqs", 2.0 ** torch.arange(num_view_freqs) * torch.pi)

        # Normalizzazione mondo -> [-1, 1], fissa per scena (non per camera)
        self.register_buffer("scene_center", torch.tensor(scene_center, dtype=torch.float32))
        self.scene_extent = float(scene_extent) if scene_extent is not None else 1.0

        # Switch per ablation: disattivare un ramo senza toccare le chiamate esterne.
        # Es. model.use_pe = False -> test "VE only"; model.use_ve = False -> "PE only".
        self.use_pe = True
        self.use_ve = True

        # Cache dei raggi per-pixel: chiave (camera.uid, H, W). Popolata a runtime,
        # non fa parte dello stato del modulo (niente parametri/gradiente dentro).
        self._view_dir_cache = {}

        n_pe = 3 * 2 * num_pos_freqs
        n_ve = 3 * 2 * num_view_freqs

        # --- Encoder a bassa risoluzione: 11 canali base + PE3D + validita' ---
        in_enc = 11 + n_pe + 1
        self.encoder = nn.Sequential(
            nn.Conv2d(in_enc, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock(hidden_dim, dilation=1),
            ResBlock(hidden_dim, dilation=2),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.feat_dim = hidden_dim

        # --- Decoder implicito: feat + rel(2) + cell(2) + VE(n_ve) ---
        in_dec = self.feat_dim + 2 + 2 + n_ve
        layers = [nn.Conv2d(in_dec, mlp_hidden, kernel_size=1), nn.LeakyReLU(0.2, inplace=True)]
        for _ in range(mlp_depth - 2):
            layers += [nn.Conv2d(mlp_hidden, mlp_hidden, kernel_size=1),
                       nn.LeakyReLU(0.2, inplace=True)]
        layers += [nn.Conv2d(mlp_hidden, out_channels, kernel_size=1)]
        self.decoder = nn.Sequential(*layers)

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

    @staticmethod
    def _fourier_encode(coords, freqs):
        # coords: (B,3,H,W) in [-1,1] -> (B, 3*2*L, H, W)
        B, _, H, W = coords.shape
        proj = coords.unsqueeze(2) * freqs.view(1, 1, -1, 1, 1)   # (B,3,L,H,W)
        enc = torch.cat([torch.sin(proj), torch.cos(proj)], dim=2)  # (B,3,2L,H,W)
        return enc.reshape(B, -1, H, W)

    def unproject(self, invdepth, camera):
        """invdepth: (B,1,H,W) inverse depth resa -> (xyz_norm (B,3,H,W), valid (B,1,H,W))."""
        B, _, H, W = invdepth.shape
        device = invdepth.device

        valid = (invdepth > 1e-6).float()
        z = 1.0 / invdepth.clamp(min=1e-6)

        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H * 2.0 - 1.0
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W * 2.0 - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')

        tanfovx = torch.tan(torch.tensor(camera.FoVx * 0.5, device=device))
        tanfovy = torch.tan(torch.tensor(camera.FoVy * 0.5, device=device))
        x_cam = gx.unsqueeze(0).unsqueeze(0) * tanfovx * z
        y_cam = gy.unsqueeze(0).unsqueeze(0) * tanfovy * z
        p_cam = torch.cat([x_cam, y_cam, z, torch.ones_like(z)], dim=1)

        inv_wv = torch.inverse(camera.world_view_transform).to(device)
        p_world = torch.einsum('bchw,cd->bdhw', p_cam, inv_wv)[:, :3]

        center = self.scene_center.view(1, 3, 1, 1)
        xyz_norm = ((p_world - center) / self.scene_extent).clamp(-1.0, 1.0)

        return xyz_norm * valid, valid

    def compute_view_dirs(self, camera, H, W, device):
        """Raggio unitario camera->pixel in coordinate mondo, (1,3,H,W).

        Non richiede depth: w=0 in omogenee -> solo la rotazione di
        world_view_transform agisce (la traslazione si annulla), quindi il
        risultato e' una DIREZIONE, non una posizione.
        """
        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H * 2.0 - 1.0
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W * 2.0 - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')

        tanfovx = torch.tan(torch.tensor(camera.FoVx * 0.5, device=device))
        tanfovy = torch.tan(torch.tensor(camera.FoVy * 0.5, device=device))
        x_cam = (gx * tanfovx).unsqueeze(0).unsqueeze(0)
        y_cam = (gy * tanfovy).unsqueeze(0).unsqueeze(0)
        z_cam = torch.ones_like(x_cam)
        w_cam = torch.zeros_like(x_cam)
        d_cam = torch.cat([x_cam, y_cam, z_cam, w_cam], dim=1)

        inv_wv = torch.inverse(camera.world_view_transform).to(device)
        d_world = torch.einsum('bchw,cd->bdhw', d_cam, inv_wv)[:, :3]
        d_world = F.normalize(d_world, dim=1, eps=1e-8)
        return d_world

    def _get_view_encoding(self, camera, view_dirs, H_out, W_out, device):
        n_ve = 3 * 2 * self.num_view_freqs
        if view_dirs is None and camera is not None:
            key = (getattr(camera, "uid", id(camera)), H_out, W_out)
            if key not in self._view_dir_cache:
                with torch.no_grad():
                    self._view_dir_cache[key] = self.compute_view_dirs(camera, H_out, W_out, device)
            view_dirs = self._view_dir_cache[key]

        if view_dirs is None:
            return torch.zeros(1, n_ve, H_out, W_out, device=device)

        if view_dirs.shape[-2:] != (H_out, W_out):
            view_dirs = F.interpolate(view_dirs, size=(H_out, W_out), mode='bilinear', align_corners=False)
            view_dirs = F.normalize(view_dirs, dim=1, eps=1e-8)

        return self._fourier_encode(view_dirs, self.view_freqs)

    def encode(self, x_lr, invdepth=None, camera=None):
        B, C, H_lr, W_lr = x_lr.shape
        device = x_lr.device

        gx = torch.abs(x_lr[:, :, :, :-1] - x_lr[:, :, :, 1:])
        gy = torch.abs(x_lr[:, :, :-1, :] - x_lr[:, :, 1:, :])
        edges_lr = F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))

        with torch.no_grad():
            x_down_up = F.interpolate(F.interpolate(x_lr, scale_factor=0.5, mode='area'),
                                      size=(H_lr, W_lr), mode='bilinear', align_corners=False)
            err_lr = x_lr - x_down_up

        yy = torch.linspace(-1, 1, H_lr, device=device)
        xx = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(yy, xx, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        n_pe = 3 * 2 * self.num_pos_freqs
        if invdepth is not None and camera is not None:
            if invdepth.dim() == 3:
                invdepth = invdepth.unsqueeze(0)
            with torch.no_grad():
                xyz_norm, valid = self.unproject(invdepth, camera)
            pos_enc = self._fourier_encode(xyz_norm, self.pos_freqs) * valid
        else:
            pos_enc = torch.zeros(B, n_pe, H_lr, W_lr, device=device)
            valid = torch.zeros(B, 1, H_lr, W_lr, device=device)

        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr, pos_enc, valid], dim=1)
        return self.encoder(inp_lr)

    def forward(self, x_lr, out_size=None, scale=None, invdepth=None, camera=None, view_dirs=None):
        B, C, H_lr, W_lr = x_lr.shape
        device = x_lr.device
        H_out, W_out = self._resolve_out_size(H_lr, W_lr, out_size, scale)

        feat = self.encode(x_lr,
                           invdepth=invdepth if self.use_pe else None,
                           camera=camera if self.use_pe else None)

        feat_coord = make_coord(H_lr, W_lr, device).unsqueeze(0).repeat(B, 1, 1, 1)

        q_coord = make_coord(H_out, W_out, device)
        grid_xy = torch.stack([q_coord[1], q_coord[0]], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)

        q_feat = F.grid_sample(feat, grid_xy, mode='nearest',
                               align_corners=False, padding_mode='border')
        q_cell_coord = F.grid_sample(feat_coord, grid_xy, mode='nearest',
                                     align_corners=False, padding_mode='border')

        q_coord_map = q_coord.unsqueeze(0).repeat(B, 1, 1, 1)
        rel = q_coord_map - q_cell_coord
        rel[:, 0] *= H_lr / 2.0
        rel[:, 1] *= W_lr / 2.0

        cell = torch.zeros_like(rel)
        cell[:, 0] = (2.0 / H_out) * (H_lr / 2.0)
        cell[:, 1] = (2.0 / W_out) * (W_lr / 2.0)

        if self.use_ve:
            view_enc = self._get_view_encoding(camera, view_dirs, H_out, W_out, device)
        else:
            n_ve = 3 * 2 * self.num_view_freqs
            view_enc = torch.zeros(1, n_ve, H_out, W_out, device=device)
        if view_enc.shape[0] != B:
            view_enc = view_enc.expand(B, -1, -1, -1)

        dec_in = torch.cat([q_feat, rel, cell, view_enc], dim=1)
        res_hr = self.decoder(dec_in)

        x_bicubic = F.interpolate(x_lr, size=(H_out, W_out), mode='bicubic', align_corners=True)
        x_final = x_bicubic + res_hr

        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }
