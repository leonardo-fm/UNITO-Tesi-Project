import torch
import torch.nn as nn
import torch.nn.functional as F

class BicubicSR(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=64, final_output_size=(800,800)):
        super().__init__()
        self.final_output_size = final_output_size
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv_out = nn.Conv2d(hidden_channels, in_channels, 3, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        x_res1 = x
        out = F.relu(self.conv2(x))
        out = self.conv3(out)
        x = x + out
        
        x = x.unsqueeze(0)
        x = F.interpolate(x, size=self.final_output_size, mode='bicubic', align_corners=False)
        x = x.squeeze(0)

        x = self.conv_out(x)
        x = x.clamp(0,1)
        return x

class BicubicSR_old(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=64, scale=4):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv4 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv5 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv_out = nn.Conv2d(hidden_channels, in_channels, 3, padding=1)
        # self.sharpen = LearnableSharpen()

    def forward(self, x):
        x = self.conv1(x)
        x_res1 = x
        out = F.relu(self.conv2(x))
        out = self.conv3(out)
        x = x + out
        out = F.relu(self.conv4(x))
        out = self.conv5(out)
        x = x + out
        x = F.interpolate(x, scale_factor=self.scale, mode='bicubic', align_corners=False)
        x = self.conv_out(x)

        # sharpen
        # x = self.sharpen(x)

        # limitare output in [-1,1]
        x = torch.tanh(x)
        return x
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class BicubicSR_AI(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=64, scale=4):
        super().__init__()
        self.scale = scale

        # encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )

        # bottleneck residual block
        self.bottleneck = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        )

        # decoder
        self.dec1 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_out = nn.Conv2d(hidden_channels, in_channels, 3, padding=1)

        # color skip adjustment
        self.color_skip = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x):
        # encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        # bottleneck residual
        b = e3 + self.bottleneck(e3)

        # decoder with skip connections
        d1 = self.dec1(b + e2)
        d2 = self.dec2(d1 + e1)

        # bicubic upscale
        up = F.interpolate(d2, scale_factor=self.scale, mode='bicubic', align_corners=False)
        out = self.conv_out(up)

        # color preservation skip
        skip = F.interpolate(self.color_skip(x), scale_factor=self.scale, mode='bicubic', align_corners=False)
        out = out + skip

        # normalize range gently
        out = torch.clamp(out, -1.0, 1.0)
        return out

import torch
import torch.nn.functional as F

def bicubic_resize(img: torch.Tensor, scale: float) -> torch.Tensor:
    if img.dim() == 3:
        img = img.unsqueeze(0)  # (1, C, H, W)
    
    H, W = img.shape[-2:]
    new_h, new_w = int(H * scale), int(W * scale)
    
    out = F.interpolate(
        img, size=(new_h, new_w), mode='bicubic', align_corners=False
    )
    return out.squeeze(0)


class PixelShuffleSR(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=64, scale=4):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels * scale**2, 3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(scale)
        self.conv_out = nn.Conv2d(hidden_channels, in_channels, 3, padding=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        x = self.pixel_shuffle(x)  # qui avviene l’upsampling ×scale
        x = self.conv_out(x)

        x = torch.tanh(x)  # limiti output [-1,1]
        return x

class LearnableSharpen(nn.Module):
    def __init__(self):
        super().__init__()
        # piccolo conv addestrabile 3x3 (inizializzato come sharpening)
        kernel = torch.tensor([
            [-1, -1, -1],
            [-1,  9, -1],
            [-1, -1, -1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.weight = nn.Parameter(kernel.repeat(3, 1, 1, 1))  # 3 canali
        self.bias = nn.Parameter(torch.zeros(3))  # opzionale

    def forward(self, x):
        x = F.pad(x, (1,1,1,1), mode='reflect')  # riflette i bordi
        return F.conv2d(x, self.weight, self.bias, padding=0, groups=3)
