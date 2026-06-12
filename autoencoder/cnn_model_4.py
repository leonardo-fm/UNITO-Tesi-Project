import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + self.block(x)


class OverfitSR(nn.Module):
    def __init__(self,
                 scale=4,
                 num_features=64,
                 num_blocks=8):
        super().__init__()

        self.scale = scale

        self.head = nn.Conv2d(3, num_features, 3, padding=1)

        self.body = nn.Sequential(
            *[ResidualBlock(num_features) for _ in range(num_blocks)]
        )

        self.tail = nn.Conv2d(num_features, 3, 3, padding=1)

    def forward(self, x):

        # upsampling bicubico
        x_up = F.interpolate(
            x,
            scale_factor=self.scale,
            mode="bicubic",
            align_corners=False
        )

        feat = self.head(x_up)
        feat = self.body(feat)

        # residuo ad alta frequenza
        res_hr = self.tail(feat)

        x_final = x_up + res_hr

        return {
            "image": torch.clamp(x_final, 0, 1),
            "residual_map": torch.abs(res_hr)
        }