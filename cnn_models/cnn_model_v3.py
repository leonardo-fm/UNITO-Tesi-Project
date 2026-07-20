import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# v3 = v2 (PE + DIL) ma con PE su coordinate 3D MONDO invece che su pixel 2D
#
#   v2: PE(u, v)   -> stessa coordinata = contenuti diversi in camere diverse
#                     => codice contraddittorio in multi-view, la rete lo ignora
#   v3: PE(x, y, z) -> stesso punto di superficie = stesso codice da ogni camera
#                     => la memorizzazione diventa PER SCENA invece che PER IMMAGINE
#
# Le XYZ si ottengono unproiettando la depth resa dal rasterizzatore. Nessun
# render aggiuntivo: invdepth e camera arrivano gia' da render_pkg.
#
# Contratto esterno invariato: forward(x_lr) -> dict con chiave "image".
# invdepth/camera sono OPZIONALI: senza, il ramo 3D e' azzerato e il modello
# degrada a un v2 senza PE (utile per A/B).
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
                 num_pos_freqs=4, scene_extent=1.0, scene_center=(0.0, 0.0, 0.0)):
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = upscale_factor

        # PE 3D: frequenze 2^0..2^(L-1) * pi. L piu' basso del v2 (4 invece di 6):
        # le alte frequenze su una depth rumorosa sfarfallano tra viste.
        self.num_pos_freqs = num_pos_freqs
        freqs = 2.0 ** torch.arange(num_pos_freqs) * torch.pi
        self.register_buffer("pos_freqs", freqs)

        # Normalizzazione mondo -> [-1, 1] (fissa per scena, NON dipendente dalla camera,
        # altrimenti il codice tornerebbe view-dependent).
        self.register_buffer("scene_center", torch.tensor(scene_center, dtype=torch.float32))
        self.scene_extent = float(scene_extent)

        # Coarse-to-fine stile BARF: 1.0 = tutte le frequenze attive.
        self.freq_alpha = 1.0

        # Canali: rgb(3) + edges(3) + err(3) + grid 2D grezza(2) + PE3D(3*2*L) + validita'(1)
        in_ch = 3 + 3 + 3 + 2 + (3 * 2 * num_pos_freqs) + 1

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

    def set_freq_alpha(self, alpha):
        # alpha in [0,1]: sblocca progressivamente le frequenze alte del PE 3D.
        self.freq_alpha = float(max(0.0, min(1.0, alpha)))

    def unproject(self, invdepth, camera):
        """invdepth: (B,1,H,W) inverse depth resa -> (xyz_norm (B,3,H,W), valid (B,1,H,W))"""
        B, _, H, W = invdepth.shape
        device = invdepth.device

        # render_pkg["depth"] e' INVERSE depth (cfr. train.py, ramo depth regularization).
        # Sul background vale ~0 -> l'inversione esploderebbe: la marchiamo invalida.
        valid = (invdepth > 1e-6).float()
        z = 1.0 / invdepth.clamp(min=1e-6)

        # Pixel -> NDC (+0.5 = centro pixel)
        ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H * 2.0 - 1.0
        xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W * 2.0 - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')

        # NDC -> raggio in camera space (convenzione 3DGS/COLMAP: x destra, y giu', z avanti)
        tanfovx = torch.tan(torch.tensor(camera.FoVx * 0.5, device=device))
        tanfovy = torch.tan(torch.tensor(camera.FoVy * 0.5, device=device))
        x_cam = gx.unsqueeze(0).unsqueeze(0) * tanfovx * z
        y_cam = gy.unsqueeze(0).unsqueeze(0) * tanfovy * z
        p_cam = torch.cat([x_cam, y_cam, z, torch.ones_like(z)], dim=1)  # (B,4,H,W)

        # Camera -> mondo. world_view_transform e' W2V trasposta (convenzione a vettore
        # riga di 3DGS: p_view = p_world @ world_view_transform), quindi si inverte e si
        # moltiplica dallo stesso lato.
        inv_wv = torch.inverse(camera.world_view_transform).to(device)
        p_world = torch.einsum('bchw,cd->bdhw', p_cam, inv_wv)[:, :3]

        # Normalizzazione fissa per scena
        center = self.scene_center.view(1, 3, 1, 1)
        xyz_norm = ((p_world - center) / self.scene_extent).clamp(-1.0, 1.0)

        return xyz_norm * valid, valid

    def positional_encoding_3d(self, xyz):
        # xyz: (B,3,H,W) in [-1,1] -> (B, 3*2*L, H, W)
        B, _, H, W = xyz.shape
        proj = xyz.unsqueeze(2) * self.pos_freqs.view(1, 1, -1, 1, 1)   # (B,3,L,H,W)
        enc = torch.cat([torch.sin(proj), torch.cos(proj)], dim=2)      # (B,3,2L,H,W)

        # Finestra coarse-to-fine sulle frequenze (BARF)
        if self.freq_alpha < 1.0:
            L = self.num_pos_freqs
            k = torch.arange(L, device=xyz.device, dtype=torch.float32)
            w = (1.0 - torch.cos(torch.pi * (self.freq_alpha * L - k).clamp(0.0, 1.0))) / 2.0
            enc = enc * w.repeat(2).view(1, 1, -1, 1, 1)

        return enc.reshape(B, -1, H, W)

    def forward(self, x_lr, invdepth=None, camera=None):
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

        # 3. Griglia 2D grezza (posizione locale nel frame, non usata come chiave di memoria)
        y = torch.linspace(-1, 1, H_lr, device=device)
        x = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # 3b. PE sulle coordinate 3D mondo (la differenza chiave rispetto al v2)
        if invdepth is not None and camera is not None:
            if invdepth.dim() == 3:
                invdepth = invdepth.unsqueeze(0)
            with torch.no_grad():
                xyz_norm, valid = self.unproject(invdepth, camera)
            pos_enc = self.positional_encoding_3d(xyz_norm) * valid
        else:
            # Fallback: nessuna geometria disponibile -> ramo 3D azzerato
            n_pe = 3 * 2 * self.num_pos_freqs
            pos_enc = torch.zeros(B, n_pe, H_lr, W_lr, device=device)
            valid = torch.zeros(B, 1, H_lr, W_lr, device=device)

        # 4. Processamento a bassa risoluzione
        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr, pos_enc, valid], dim=1)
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
