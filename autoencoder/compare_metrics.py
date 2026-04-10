import argparse
import numpy as np
import torch
import lpips
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_image(path):
    img = Image.open(path).convert("RGB")
    img = np.array(img).astype(np.float32) / 255.0
    return img


def compute_psnr(img1, img2):
    return peak_signal_noise_ratio(img1, img2, data_range=1.0)


def compute_ssim(img1, img2):
    return structural_similarity(img1, img2, channel_axis=2, data_range=1.0)


def compute_lpips(img1, img2, net='alex'):
    loss_fn = lpips.LPIPS(net=net)

    t1 = torch.from_numpy(img1).permute(2,0,1).unsqueeze(0) * 2 - 1
    t2 = torch.from_numpy(img2).permute(2,0,1).unsqueeze(0) * 2 - 1

    with torch.no_grad():
        d = loss_fn(t1, t2)

    return d.item()


def compare(original_path, reconstructed_path):
    img1 = load_image(original_path)
    img2 = load_image(reconstructed_path)

    if img1.shape != img2.shape:
        raise ValueError("Le immagini devono avere la stessa risoluzione")

    psnr = compute_psnr(img1, img2)
    ssim = compute_ssim(img1, img2)
    lpips_value = compute_lpips(img1, img2)

    print(f"PSNR  : {psnr:.4f}")
    print(f"SSIM  : {ssim:.4f}")
    print(f"LPIPS : {lpips_value:.4f}")