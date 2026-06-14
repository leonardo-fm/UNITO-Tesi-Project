import torch
import torch.nn as nn
import torch.nn.functional as F

class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, hidden_dim=64, final_size=(1080, 1920)):
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = 4 
        self.out_channels = out_channels
        
        # Ingressi dinamici: canali originari + 3 per i bordi + 3 per l'errore + 2 per le coordinate
        total_inp_channels = in_channels + out_channels + out_channels + 2
        
        # Architettura a blocchi residuali per migliorare l'estrazione delle alte frequenze
        self.conv_init = nn.Sequential(
            nn.Conv2d(total_inp_channels, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Blocco residuale interno per elaborare le relazioni inter-canale (sub-pixel)
        self.res_block = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        )
        
        # Layer di proiezione finale prima del PixelShuffle
        self.conv_out = nn.Conv2d(hidden_dim, out_channels * (self.upscale_factor ** 2), kernel_size=1)
        self.pixel_shuffle = nn.PixelShuffle(self.upscale_factor)

        # Inizializzazione dei pesi
        for m in [self.conv_init[0], self.res_block[0], self.res_block[2]]:
            nn.init.kaiming_normal_(m.weight, a=0.2)
            nn.init.zeros_(m.bias)
            
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x_lr):
        B, C, H_lr, W_lr = x_lr.shape
        device = x_lr.device
        
        # Si assume che il primo fotogramma (primi 'out_channels' canali) sia il riferimento geometrico
        x_ref = x_lr[:, :self.out_channels, :, :]
        
        # 1. Calcolo dei bordi sul fotogramma di riferimento tramite Sobel
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        
        # Applicazione del filtro separatamente per ogni canale del riferimento e media
        gx = F.conv2d(x_ref.view(-1, 1, H_lr, W_lr), sobel_x, padding=1).view(B, self.out_channels, H_lr, W_lr)
        gy = F.conv2d(x_ref.view(-1, 1, H_lr, W_lr), sobel_y, padding=1).view(B, self.out_channels, H_lr, W_lr)
        edges_lr = torch.sqrt(gx**2 + gy**2 + 1e-6)

        # 2. Errore di ricostruzione sul fotogramma di riferimento
        with torch.no_grad():
            x_down_up = F.interpolate(F.interpolate(x_ref, scale_factor=0.5, mode='area'), 
                                     size=(H_lr, W_lr), mode='bilinear', align_corners=False)
            err_lr = x_ref - x_down_up

        # 3. Mappa delle coordinate normalizzate
        y = torch.linspace(-1, 1, H_lr, device=device)
        x = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # 4. Concatenazione di tutti i fotogrammi (sub-pixel shifted) con le feature estratte
        inp_lr = torch.cat([x_lr, edges_lr, err_lr, grid_lr], dim=1)
        
        # Avanzamento nella rete con connessione residuale short-cut
        feat = self.conv_init(inp_lr)
        feat = feat + self.res_block(feat)
        res_features = self.conv_out(feat)

        # 5. Riorganizzazione spaziale tramite PixelShuffle
        res_hr = self.pixel_shuffle(res_features)
        
        if res_hr.shape[2:] != self.final_size:
            res_hr = F.interpolate(res_hr, size=self.final_size, mode='bilinear', align_corners=True)

        # 6. Interpolazione bicubica del solo fotogramma di riferimento come base strutturale
        x_bicubic = F.interpolate(x_ref, size=self.final_size, mode='bicubic', align_corners=True)
        
        x_final = x_bicubic + res_hr
        
        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }