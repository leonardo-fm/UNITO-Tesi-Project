import torch
import torch.nn as nn
import torch.nn.functional as F

class GaussianImplicitUpscaler(nn.Module):
    def __init__(self, out_channels=3, hidden_dim=64, final_size=(1080, 1920)):
        super().__init__()
        self.final_size = final_size
        
        # Calcoliamo il fattore di scala approssimativo (es. 4x)
        # Usiamo PixelShuffle per un upscale neurale vero, non matematico.
        self.upscale_factor = 4 
        
        # Input (11 canali) -> Output (out_channels * upscale_factor^2)
        # Questo permette alla rete di generare i pixel mancanti nei canali
        self.mlp = nn.Sequential(
            nn.Conv2d(11, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, out_channels * (self.upscale_factor ** 2), kernel_size=1)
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

class GaussianImplicitUpscalerYCbCr(nn.Module):
    def __init__(self, hidden_dim=64, final_size=(1080, 1920)):
        super().__init__()
        self.final_size = final_size
        
        # Calcoliamo il fattore di scala approssimativo (es. 4x)
        # Usiamo PixelShuffle per un upscale neurale vero, non matematico.
        self.upscale_factor = 4 
        
        # MODIFICA: out_channels diventa 1 perché processiamo SOLO la Luminanza (Y).
        # Input (5 canali) -> Output (1 * upscale_factor^2 = 16)
        # I 5 canali di input sono: Y_lr (1), edges_lr (1), err_lr (1), grid_lr (2)
        self.mlp = nn.Sequential(
            nn.Conv2d(5, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, 1 * (self.upscale_factor ** 2), kernel_size=1)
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

    def forward(self, x_lr_rgb):
        B, C, H_lr, W_lr = x_lr_rgb.shape
        device = x_lr_rgb.device
        
        # ---------------------------------------------------------------------
        # MODIFICA: Scomposizione in YCbCr (Luminanza e Crominanza)
        # ---------------------------------------------------------------------
        R = x_lr_rgb[:, 0:1, :, :]
        G = x_lr_rgb[:, 1:2, :, :]
        B_ch = x_lr_rgb[:, 2:3, :, :]
        
        # Estraiamo la sola Luminanza Y su cui lavorerà la CNN
        Y_lr = 0.299 * R + 0.587 * G + 0.114 * B_ch
        # Estraiamo i canali colore Cb e Cr
        Cb_lr = -0.1687 * R - 0.3313 * G + 0.5 * B_ch
        Cr_lr = 0.5 * R - 0.4187 * G - 0.0813 * B_ch

        # ---------------------------------------------------------------------
        # Calcolo delle Feature SOLO sulla Luminanza (Y_lr ha 1 solo canale)
        # ---------------------------------------------------------------------
        # 1. Bordi LR della Luminanza (Padding con replica per evitare linee nere)
        gx = torch.abs(Y_lr[:, :, :, :-1] - Y_lr[:, :, :, 1:])
        gy = torch.abs(Y_lr[:, :, :-1, :] - Y_lr[:, :, 1:, :])
        edges_lr = F.pad(gx, (0, 1, 0, 0), mode='replicate') + F.pad(gy, (0, 0, 0, 1), mode='replicate')

        # 2. Errore LR della Luminanza
        with torch.no_grad():
            Y_down_up = F.interpolate(F.interpolate(Y_lr, scale_factor=0.5, mode='area'), 
                                     size=(H_lr, W_lr), mode='bilinear', align_corners=False)
            err_lr = Y_lr - Y_down_up

        # 3. Griglia LR (Coordinate spaziali)
        y = torch.linspace(-1, 1, H_lr, device=device)
        x = torch.linspace(-1, 1, W_lr, device=device)
        grid_lr = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=0).unsqueeze(0).repeat(B, 1, 1, 1)

        # 4. Processamento MLP a BASSA RISOLUZIONE (Input di 5 canali totali)
        inp_lr = torch.cat([Y_lr, edges_lr, err_lr, grid_lr], dim=1)
        res_features = self.mlp(inp_lr)

        # 5. UPSCALE NEURALE (PixelShuffle applicato solo alle feature di Y)
        res_hr_Y = self.pixel_shuffle(res_features)
        
        # Adattiamo alla dimensione finale richiesta
        if res_hr_Y.shape[2:] != self.final_size:
            res_hr_Y = F.interpolate(res_hr_Y, size=self.final_size, mode='bilinear', align_corners=True)

        # 6. Base Bicubica per la sola Luminanza
        Y_bicubic = F.interpolate(Y_lr, size=self.final_size, mode='bicubic', align_corners=True)
        Y_final = Y_bicubic + res_hr_Y

        # ---------------------------------------------------------------------
        # MODIFICA: Upscale veloce dei Colori (Bicubica) e Ricomposizione RGB
        # ---------------------------------------------------------------------
        # Upscaliamo Cb e Cr in modo ignorante e veloce con la bicubica
        Cb_final = F.interpolate(Cb_lr, size=self.final_size, mode='bicubic', align_corners=True)
        Cr_final = F.interpolate(Cr_lr, size=self.final_size, mode='bicubic', align_corners=True)

        # Riconversione matematica da YCbCr a RGB ad alta risoluzione
        R_hr = Y_final + 1.402 * Cr_final
        G_hr = Y_final - 0.34414 * Cb_final - 0.71414 * Cr_final
        B_hr = Y_final + 1.772 * Cb_final
        
        x_final_rgb = torch.cat([R_hr, G_hr, B_hr], dim=1)
        
        return {
            "image": torch.clamp(x_final_rgb, 0, 1),
            "residual_map": torch.abs(res_hr_Y) # Ora mostra i dettagli puri della luce nitida
        }