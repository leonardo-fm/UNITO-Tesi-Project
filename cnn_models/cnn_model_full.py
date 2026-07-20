import torch
import torch.nn as nn
import torch.nn.functional as F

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
    def __init__(self, in_channels=3, out_channels=3, hidden_dim=64, upscale_factor=4, final_size=(1080, 1920)):
        super().__init__()
        self.final_size = final_size
        self.upscale_factor = upscale_factor 
        
        # Processamento delle feature a bassa risoluzione ed espansione dei canali
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            ResBlock(hidden_dim),
            ResBlock(hidden_dim),
            nn.Conv2d(hidden_dim, out_channels * (self.upscale_factor ** 2), kernel_size=3, padding=1)
        )
        
        # Modulo di upsampling neurale basato sulla riorganizzazione dei canali
        self.pixel_shuffle = nn.PixelShuffle(self.upscale_factor)

        # Inizializzazione dei pesi per tutti i layer convoluzionali
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_lr):
        # 1. Estrazione delle feature ed espansione dello spazio dei canali a bassa risoluzione
        features = self.feature_extractor(x_lr)
        
        # 2. Upscale tramite PixelShuffle (conversione da canali a risoluzione spaziale)
        x_hr = self.pixel_shuffle(features)
        
        # 3. Allineamento alla dimensione finale se non perfettamente coincidente con l'upscale spaziale
        if x_hr.shape[2:] != self.final_size:
            x_hr = F.interpolate(x_hr, size=self.final_size, mode='bilinear', align_corners=True)
            
        return {
            "image": torch.clamp(x_hr, 0, 1)
        }