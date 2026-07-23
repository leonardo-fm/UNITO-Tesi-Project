import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# v3_VE = template v2, ma il side-channel geometrico e' un VIEW ENCODING:
# la direzione di vista per-pixel grezza (3 canali, raggio unitario
# camera->pixel in coordinate mondo), al posto del PE di Fourier di v2/v3.
#
# Ispirazione: gaussian_renderer/__init__.py valuta le SH lungo
# dir_pp = (xyz_gaussiana - camera_center) normalizzato, cioe' la direzione di
# vista PER-GAUSSIANA. Qui serve la versione PER-PIXEL: il raggio
# camera->pixel, che dipende solo da intrinseci (FoV) e rotazione della
# camera — NON dalla depth, perche' una direzione non trasla.
#
# Razionale del raggio grezzo (niente sin/cos): la dipendenza dal punto di
# vista (speculari, esposizione per-foto, errore 3DGS view-dependent) e' a
# bassa frequenza angolare -> 3 canali lisci bastano e generalizzano tra
# viste; frequenze alte sulla direzione permetterebbero di memorizzare le
# singole viste di training. E' lo stesso motivo per cui le SH usano gradi
# bassi.
#
# Matematica verificata (scratchpad/verify_view_dirs.py su lego):
# raggio centrale == asse ottico (dot 1.000000), angolo d'angolo == diagonale
# FoV (24.30 deg), raggi orientati verso il baricentro della scena.
#
# Contratto esterno invariato: forward(x_lr) -> dict con chiave "image".
# view_dirs e' OPZIONALE: senza, il ramo e' azzerato e il modello degrada a
# un v2 senza PE (fallback A/B, come v3).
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


class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, out_channels=3, hidden_dim=64, upscale_factor=2, final_size=(1080, 1920),
                 scene_extent=None, scene_center=None):
        # scene_extent / scene_center accettati solo per compatibilita' di
        # firma con la costruzione in train.py: senza unproiezione non servono.
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = upscale_factor

        # Canali: rgb(3) + edges(3) + err(3) + grid 2D grezza(2) + view_dirs(3)
        in_ch = 3 + 3 + 3 + 2 + 3

        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock(hidden_dim, dilation=1),
            ResBlock(hidden_dim, dilation=2),
            nn.Conv2d(hidden_dim, out_channels * (self.upscale_factor ** 2), kernel_size=3, padding=1)
        )
        self.pixel_shuffle = nn.PixelShuffle(self.upscale_factor)

        for m in self.mlp:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @staticmethod
    @torch.no_grad()
    def compute_view_dirs(camera, H, W, device="cuda"):
        """Raggi di vista per-pixel in coordinate MONDO, (1,3,H,W), unitari.

        Pixel -> NDC (+0.5 = centro pixel), NDC -> raggio camera space via
        tanfov (convenzione 3DGS/COLMAP: x destra, y giu', z avanti), poi
        rotazione camera -> mondo. Solo il blocco 3x3: le direzioni non
        traslano (componente omogenea 0), quindi niente depth.
        """
        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H * 2.0 - 1.0
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W * 2.0 - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')

        tanfovx = math.tan(camera.FoVx * 0.5)
        tanfovy = math.tan(camera.FoVy * 0.5)
        d_cam = torch.stack([gx * tanfovx, gy * tanfovy, torch.ones_like(gx)], dim=0)  # (3,H,W)

        # world_view_transform e' W2V TRASPOSTA (convenzione a vettore riga di
        # 3DGS: p_view = p_world @ W): si inverte e si moltiplica dallo stesso
        # lato, prendendo solo la rotazione.
        inv_wv = torch.inverse(camera.world_view_transform).to(device)
        d_world = torch.einsum('chw,cd->dhw', d_cam, inv_wv[:3, :3])

        d_world = d_world / d_world.norm(dim=0, keepdim=True).clamp(min=1e-8)
        return d_world.unsqueeze(0)  # (1,3,H,W)

    def forward(self, x_lr, view_dirs=None):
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

        # 3. Griglia 2D grezza (posizione locale nel frame)
        y = torch.linspace(-1, 1, H_lr, device=device)
        x = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # 3b. View encoding: raggi grezzi (la differenza chiave rispetto a v2/v3)
        if view_dirs is not None:
            if view_dirs.dim() == 3:
                view_dirs = view_dirs.unsqueeze(0)
            view_dirs = view_dirs.to(device)
            if view_dirs.shape[-2:] != (H_lr, W_lr):
                view_dirs = F.interpolate(view_dirs, size=(H_lr, W_lr), mode='bilinear',
                                          align_corners=False)
                view_dirs = view_dirs / view_dirs.norm(dim=1, keepdim=True).clamp(min=1e-8)
            view_dirs = view_dirs.expand(B, -1, -1, -1)
        else:
            # Fallback: nessuna camera -> ramo azzerato (= v2 senza PE)
            view_dirs = torch.zeros(B, 3, H_lr, W_lr, device=device)

        # 4. Processamento a bassa risoluzione
        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr, view_dirs], dim=1)
        res_features = self.mlp(inp_lr)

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
