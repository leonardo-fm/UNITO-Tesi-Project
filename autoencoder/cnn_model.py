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

class CNN_HR_Residual_SR(nn.Module):
    def __init__(self, in_channels=3, num_features=64, num_blocks=5, scale_factor=1):
        super().__init__()
        self.scale_factor = scale_factor
        self.head = nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.body = nn.Sequential(*[ResidualBlock(num_features) for _ in range(num_blocks)])
        
        # layer finale produce direttamente il numero di canali dell'immagine
        self.tail = nn.Conv2d(num_features, in_channels, kernel_size=3, padding=1)
    
    def forward(self, x):
        feat = self.relu(self.head(x))
        res = self.body(feat)
        res = self.tail(res)
        
        # upscaling tramite interpolate invece del pixel shuffle
        out = F.interpolate(res, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        
        # input LR upscalato per residuo
        x_up = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        return out + x_up