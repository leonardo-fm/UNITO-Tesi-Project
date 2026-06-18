import torch
import torch.nn as nn
import torch.nn.functional as F

# Blocco residuo standard
class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)
    def forward(self, x):
        return self.act(x + self.conv(x))

class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, out_channels=3, hidden_dim=64, upscale_factor=2, final_size=(1080, 1920)):
        super().__init__()
        self.final_size = final_size
        
        # Calcoliamo il fattore di scala approssimativo (es. 4x)
        # Usiamo PixelShuffle per un upscale neurale vero, non matematico.
        self.upscale_factor = upscale_factor 
        
        # Input (11 canali) -> Output (out_channels * upscale_factor^2)
        # Questo permette alla rete di generare i pixel mancanti nei canali
        self.mlp = nn.Sequential(
            nn.Conv2d(11, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 3 ResBlocks equivalgono a 6 layer convoluzionali stabili
            ResBlock(hidden_dim), # al momento solo 1 che coì siamo veloci e va abbastanza bene
            ResBlock(hidden_dim),
            
            # Layer finale modificato a kernel_size=3 per eliminare gli artefatti a scacchiera
            nn.Conv2d(hidden_dim, out_channels * (self.upscale_factor ** 2), kernel_size=3, padding=1)
        )
        
        self.pixel_shuffle = nn.PixelShuffle(self.upscale_factor)

        # Inizializzazione standard
        for m in self.mlp:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2)
                nn.init.zeros_(m.bias)
        
        # L'ultimo layer parte da quasi zero per stabilità
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x_lr):
        B, C, H_lr, W_lr = x_lr.shape
        device = x_lr.device
        
        # 1. Bordi LR (Input fondamentale per la nitidezza)
        gx = torch.abs(x_lr[:, :, :, :-1] - x_lr[:, :, :, 1:])
        gy = torch.abs(x_lr[:, :, :-1, :] - x_lr[:, :, 1:, :])
        edges_lr = F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))

        # 2. Errore LR (Indizio su cosa manca)
        with torch.no_grad():
            x_down_up = F.interpolate(F.interpolate(x_lr, scale_factor=0.5, mode='area'), 
                                     size=(H_lr, W_lr), mode='bilinear', align_corners=False)
            err_lr = x_lr - x_down_up

        # 3. Griglia LR (Coordinate spaziali)
        y = torch.linspace(-1, 1, H_lr, device=device)
        x = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # 4. Processamento MLP a BASSA RISOLUZIONE (Velocissimo)
        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr], dim=1)
        res_features = self.mlp(inp_lr)

        # 5. UPSCALE NEURALE (PixelShuffle)
        # Invece di interpolare, riorganizziamo i canali per creare risoluzione
        res_hr = self.pixel_shuffle(res_features)
        
        # Adattiamo alla dimensione finale richiesta (se diversa dal fattore di scala)
        if res_hr.shape[2:] != self.final_size:
            res_hr = F.interpolate(res_hr, size=self.final_size, mode='bilinear', align_corners=True)

        # 6. Base Bicubica per il residuo
        x_bicubic = F.interpolate(x_lr, size=self.final_size, mode='bicubic', align_corners=True)
        
        x_final = x_bicubic + res_hr
        
        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }