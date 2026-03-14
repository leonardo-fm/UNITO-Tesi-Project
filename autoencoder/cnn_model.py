import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return out + residual

class PSFLayer(nn.Module):
    def __init__(self, channels=3, kernel_size=7):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        kernel = torch.zeros(channels, 1, kernel_size, kernel_size)
        center = kernel_size // 2
        kernel[:, 0, center, center] = 1.0
        self.kernel = nn.Parameter(kernel)

    def forward(self, x):
        k = self.kernel / (self.kernel.sum(dim=(2,3), keepdim=True) + 1e-8)
        padding = self.kernel_size // 2
        return F.conv2d(x, k, padding=padding, groups=self.channels)

class CNN_HR_Residual_SR(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=5, scale_factor=1, final_size=(1920, 1080)):
        super().__init__()
        self.scale_factor = scale_factor
        self.final_size = final_size

        self.head = nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.body = nn.Sequential(*[ResidualBlock(num_features) for _ in range(num_blocks)])
        
        # layer finale produce direttamente il numero di canali dell'immagine
        self.tail = nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)
    
    def forward(self, x):
        feat = self.relu(self.head(x))
        res = self.body(feat)
        res = self.tail(res)
        res = res * 0.1 # riduzione ampiezza del residuo
        
        # upscaling tramite interpolate invece del pixel shuffle
        out = F.interpolate(res, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        
        # input LR upscalato per residuo
        x_up = F.interpolate(x[:, :3, :, :], scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        image = out + x_up
        image = F.interpolate(image, size=self.final_size, mode='bilinear', align_corners=False)
        return image

class ProgressiveCNN_HR_SR(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, num_features=64, num_blocks=5, scale_factor=1, kernel_size=3, final_size=(1920,1080), steps=2):
        super().__init__()
        self.final_size = final_size
        self.steps = steps  # numero di step progressivi

        # layer iniziale
        self.head = nn.Conv2d(in_channels, num_features, kernel_size=kernel_size, padding=1)
        self.relu = nn.ReLU(inplace=True)

        # dividiamo i blocchi residui tra gli step
        blocks_per_step = num_blocks // steps
        self.blocks = nn.ModuleList([
            nn.Sequential(*[ResidualBlock(num_features) for _ in range(blocks_per_step)])
            for _ in range(steps)
        ])

        # blocco PSF
        self.psf = PSFLayer(channels=out_channels, kernel_size=kernel_size)

        # tail produce i canali dell'immagine
        self.tail = nn.Conv2d(num_features, out_channels, kernel_size=kernel_size, padding=1)

    def forward(self, x):
        # input iniziale
        x_up = x  # input originale LR
        feat = self.relu(self.head(x_up))
        residuals_list = []  # per salvare i residui ad ogni step

        # dimensione intermedia ad ogni step
        current_size = (x_up.shape[-2], x_up.shape[-1])
        final_H, final_W = self.final_size

        for i, step_blocks in enumerate(self.blocks):
            # processa con i blocchi residui di questo step
            feat = step_blocks(feat)
            res = self.tail(feat) * 0.1  # residuo ridotto

            # calcola la nuova dimensione per questo step
            scale_H = current_size[0] + (final_H - current_size[0]) * (i+1) // self.steps
            scale_W = current_size[1] + (final_W - current_size[1]) * (i+1) // self.steps
            new_size = (scale_H, scale_W)

            # upscaling del residuo e input
            res_up = F.interpolate(res, size=new_size, mode='bilinear', align_corners=False)
            x_up_rgb = F.interpolate(x_up[:, :3, :, :], size=new_size, mode='bilinear', align_corners=False)

            # output di questo step
            x_up = x_up_rgb + res_up
            # PSF
            # x_up = self.psf(x_up)

            # aggiorniamo feat per il prossimo step (riinterpolato)
            feat = F.interpolate(feat, size=new_size, mode='bilinear', align_corners=False)

            # riduce i canali a 1 usando la media
            res_map = res_up.mean(dim=1, keepdim=True)  # shape: [B,1,H,W]

            # normalizza spazialmente
            res_min = torch.amin(res_map, dim=(2,3), keepdim=True)
            res_max = torch.amax(res_map, dim=(2,3), keepdim=True)
            res_norm = (res_map - res_min) / (res_max - res_min + 1e-8)  # shape: [B,1,H,W]

            residuals_list.append(res_norm)

        # restituisce HR finale e residuo normalizzato dell’ultimo step
        residuals_map = residuals_list[-1]
        return {"image": x_up, "residuals_map": residuals_map}