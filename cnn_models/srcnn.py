import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# SRCNN (Dong et al., "Image Super-Resolution Using Deep Convolutional
# Networks", ECCV 2014). Architettura 9-5-5, canale SINGOLO (luminanza Y).
# Pesi pre-addestrati: repo yjn870/SRCNN-pytorch (srcnn_x2.pth / srcnn_x4.pth).
#
# Uso nella tesi (TODO 1A): SRCNN FROZEN come BASE dell'upscaler al posto della
# bicubica. Il contratto resta: dato il render LR, produce una base full-res su
# cui cnn_model_v3 somma il proprio residuo.
#
# SRCNN opera sulla Y gia' portata a risoluzione target con bicubica; Cb/Cr
# restano bicubici (come nel training/eval originale, dove il PSNR e' sulla Y).
# Le conversioni usano le stesse formule BT.601 di yjn870 (scala [0,255]) per
# non spostare la distribuzione rispetto ai pesi.
# ============================================================================


class SRCNN(nn.Module):
    """9-5-5, 1 canale. Input: Y a risoluzione target in [0,1]. Output: Y raffinata."""
    def __init__(self, num_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=9 // 2)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=5 // 2)
        self.conv3 = nn.Conv2d(32, num_channels, kernel_size=5, padding=5 // 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x


# --- Conversioni RGB<->YCbCr (BT.601, scala [0,255]), differenziabili ---------
# img: (B,3,H,W). Coefficienti identici a yjn870/SRCNN-pytorch utils.py.

def rgb_to_ycbcr(img):
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    y  = 16.  + (64.738 * r + 129.057 * g + 25.064 * b) / 256.
    cb = 128. + (-37.945 * r - 74.494 * g + 112.439 * b) / 256.
    cr = 128. + (112.439 * r - 94.154 * g - 18.285 * b) / 256.
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb(img):
    y, cb, cr = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    r = 298.082 * y / 256. + 408.583 * cr / 256. - 222.921
    g = 298.082 * y / 256. - 100.291 * cb / 256. - 208.120 * cr / 256. + 135.576
    b = 298.082 * y / 256. + 516.412 * cb / 256. - 276.836
    return torch.cat([r, g, b], dim=1)


class SRCNNBase(nn.Module):
    """Base full-res appresa (SRCNN frozen) come drop-in della bicubica.

    forward(x_lr, final_size) -> RGB (B,3,Hf,Wf) in [0,1], differenziabile
    rispetto a x_lr (il gradiente verso le gaussiane passa nel ramo no-detach).
    """
    def __init__(self, weights_path=None):
        super().__init__()
        self.net = SRCNN(num_channels=1)
        if weights_path:
            sd = torch.load(weights_path, map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            self.net.load_state_dict(sd)
        # frozen: nessun aggiornamento dei pesi
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    def train(self, mode=True):
        # resta sempre in eval: e' un modulo frozen
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x_lr, final_size):
        x_bic = F.interpolate(x_lr, size=final_size, mode='bicubic', align_corners=True).clamp(0, 1)
        ycbcr = rgb_to_ycbcr(x_bic * 255.0)
        y = (ycbcr[:, 0:1] / 255.0)
        y_sr = self.net(y).clamp(0, 1) * 255.0
        ycbcr_sr = torch.cat([y_sr, ycbcr[:, 1:2], ycbcr[:, 2:3]], dim=1)
        rgb = ycbcr_to_rgb(ycbcr_sr) / 255.0
        return rgb.clamp(0, 1)
