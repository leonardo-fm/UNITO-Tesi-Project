"""
cnn_test_2.py — Smart-downsampling experiment (single image, standalone).

Question (thesis reframe, see CLAUDE.md): the real goal is NOT super-resolution but
*efficient low-res training* — recover a result close to the 4K GT from a cheaper
low-res signal. Here we control the downsampling, so: does a LEARNED downsampling
operator (which encodes recoverable high-frequency into the LR) let the SAME v2
upscaler reconstruct the HR better than a plain honest low-pass downsample?

Two runs on the same image, same iterations, same loss:
  A) BASELINE : plain fixed downsample  -> train v2 only.
  B) LEARNED  : LearnableDownsampler (jointly trained with v2).

We report PSNR/SSIM/LPIPS for both, AND the "LR drift" of the learned LR vs the plain
LR. A recon gain that comes with a large LR drift is autoencoder cheating (an LR the
Gaussians could never render), not a usable smart-downsampling — so both numbers matter.

cnn_model_v2 is imported unchanged and NOT modified.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
import lpips

from cnn_models import cnn_model_v2 as cnn_model
from cnn_models.learnable_downsampler import LearnableDownsampler

lpips_fn = lpips.LPIPS(net='vgg').cuda().eval()


# ---------------------------------------------------------------- helpers ----

def load_image(path):
    img = Image.open(path).convert("RGB")
    return transforms.ToTensor()(img).unsqueeze(0)

def tensor_to_pil(tensor):
    tensor = tensor.detach().clamp(0, 1).cpu().squeeze(0)
    return transforms.ToPILImage()(tensor)

def plain_downsample(img, scale=4, mode="area"):
    """The honest baseline LR: an anti-aliased low-pass downsample."""
    h, w = img.shape[-2:]
    size = (h // scale, w // scale)
    if mode == "area":
        return F.interpolate(img, size=size, mode="area")
    return F.interpolate(img, size=size, mode="bilinear", align_corners=False)

def compute_metrics(image, gt):
    if image.dim() == 4:
        image = image.squeeze(0)
    if gt.dim() == 4:
        gt = gt.squeeze(0)

    mse = torch.mean((image - gt) ** 2)
    psnr = -10.0 * torch.log10(mse)

    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
    gt_np = gt.detach().cpu().permute(1, 2, 0).numpy()
    ssim_val = ssim_fn(image_np, gt_np, data_range=1.0, channel_axis=2)

    lpips_val = lpips_fn(image.unsqueeze(0), gt.unsqueeze(0)).item()
    return psnr.item(), ssim_val.item(), lpips_val

def get_spatial_high_freq_loss_pct(image_su, gt_image, percentage=20):
    if image_su.dim() == 3:
        image_su = image_su.unsqueeze(0)
        gt_image = gt_image.unsqueeze(0)

    fft_su = torch.fft.fftshift(torch.fft.fft2(image_su, dim=(-2, -1)), dim=(-2, -1))
    fft_gt = torch.fft.fftshift(torch.fft.fft2(gt_image, dim=(-2, -1)), dim=(-2, -1))

    B, C, H, W = fft_su.shape
    max_radius = min(H, W) // 2
    radius = int(max_radius * (percentage / 100.0))

    Y, X = torch.meshgrid(torch.arange(H, device=image_su.device),
                          torch.arange(W, device=image_su.device), indexing='ij')
    dist = torch.sqrt((X - W // 2) ** 2 + (Y - H // 2) ** 2)
    high_pass_mask = (dist > radius).float().unsqueeze(0).unsqueeze(0)

    high_su = torch.fft.ifft2(torch.fft.ifftshift(fft_su * high_pass_mask, dim=(-2, -1)), dim=(-2, -1)).real
    high_gt = torch.fft.ifft2(torch.fft.ifftshift(fft_gt * high_pass_mask, dim=(-2, -1)), dim=(-2, -1)).real
    return F.mse_loss(high_su, high_gt)

def recon_loss(pred, hr):
    l1 = F.l1_loss(pred, hr)
    spatial = get_spatial_high_freq_loss_pct(pred, hr, percentage=20)
    lam = 0.75
    return l1 * lam + spatial * (1 - lam)

# ---------------------------------------------------------------- runs -------

def train_baseline(hr, scale, final_size, iterations, device):
    """Fixed plain downsample -> train v2 only."""
    lr = plain_downsample(hr, scale).to(device)
    model = cnn_model.GaussianImplicitUpscaler(
        hidden_dim=64, final_size=final_size, upscale_factor=scale).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)

    history = []
    for i in range(iterations + 1):
        opt.zero_grad()
        pred = model(lr)["image"]
        loss = recon_loss(pred, hr)
        loss.backward()
        opt.step()
        history.append(loss.item())
        if i % max(1, iterations // 10) == 0:
            print(f"  [baseline] iter {i:5d} | loss {loss.item():.6f}")

    with torch.no_grad():
        pred = model(lr)["image"].detach()
    return pred, lr.detach(), history

def train_learned(hr, scale, final_size, iterations, device, lr_guidance=0.0):
    """LearnableDownsampler + v2, jointly trained.

    lr_guidance > 0 pins the learned LR toward the plain LR (keeps it plausible /
    Gaussian-renderable). 0.0 = fully free (measures the raw ceiling of the idea).
    """
    plain_lr = plain_downsample(hr, scale).to(device)
    down = LearnableDownsampler(scale=scale, hidden=32, n_blocks=2).to(device)
    model = cnn_model.GaussianImplicitUpscaler(
        hidden_dim=64, final_size=final_size, upscale_factor=scale).to(device)
    opt = optim.Adam(list(down.parameters()) + list(model.parameters()), lr=1e-3)

    history = []
    for i in range(iterations + 1):
        opt.zero_grad()
        lr = down(hr)
        pred = model(lr)["image"]
        loss = recon_loss(pred, hr)
        if lr_guidance > 0:
            loss = loss + lr_guidance * F.l1_loss(lr, plain_lr)
        loss.backward()
        opt.step()
        history.append(loss.item())
        if i % max(1, iterations // 10) == 0:
            drift = F.l1_loss(lr, plain_lr).item()
            print(f"  [learned ] iter {i:5d} | loss {loss.item():.6f} | LR drift {drift:.6f}")

    with torch.no_grad():
        lr = down(hr)
        pred = model(lr)["image"].detach()
        drift = F.l1_loss(lr, plain_lr).item()
    return pred, lr.detach(), history, drift

def run_experiment(image_path, output_dir, iterations=4000, scale=4,
                   lr_guidance=0.0, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    hr = load_image(image_path).to(device)
    # crop HR to a multiple of `scale` so LR/HR grids line up exactly
    # (PixelUnshuffle in the learned downsampler needs exact divisibility)
    h, w = hr.shape[-2], hr.shape[-1]
    hr = hr[..., : (h // scale) * scale, : (w // scale) * scale]
    final_size = (hr.shape[-2], hr.shape[-1])

    print("\n=== A) BASELINE: plain downsample + v2 ===")
    pred_a, lr_a, hist_a = train_baseline(hr, scale, final_size, iterations, device)
    psnr_a, ssim_a, lpips_a = compute_metrics(pred_a, hr)

    print(f"\n=== B) LEARNED: smart downsample + v2 (lr_guidance={lr_guidance}) ===")
    pred_b, lr_b, hist_b, drift = train_learned(
        hr, scale, final_size, iterations, device, lr_guidance)
    psnr_b, ssim_b, lpips_b = compute_metrics(pred_b, hr)

    # ----- report -----
    print("\n============ RESULTS ============")
    print(f"{'':22s}{'PSNR':>9s}{'SSIM':>9s}{'LPIPS':>9s}")
    print(f"{'A) plain downsample':22s}{psnr_a:9.4f}{ssim_a:9.4f}{lpips_a:9.4f}")
    print(f"{'B) learned downsample':22s}{psnr_b:9.4f}{ssim_b:9.4f}{lpips_b:9.4f}")
    print(f"{'delta (B - A)':22s}{psnr_b - psnr_a:9.4f}{ssim_b - ssim_a:9.4f}{lpips_b - lpips_a:9.4f}")
    print(f"\nLearned-LR drift vs plain-LR (mean |.|): {drift:.6f}")
    print("  -> large drift + big PSNR gain = autoencoder cheating, not a usable downsampler.")
    print("=================================\n")

    # ----- save artifacts -----
    tensor_to_pil(pred_a).save(os.path.join(output_dir, "recon_A_plain.png"))
    tensor_to_pil(pred_b).save(os.path.join(output_dir, "recon_B_learned.png"))
    tensor_to_pil(lr_a).save(os.path.join(output_dir, "lr_A_plain.png"))
    tensor_to_pil(lr_b).save(os.path.join(output_dir, "lr_B_learned.png"))
    # amplified LR difference, to visualise what the smart downsample encoded
    lr_diff = (lr_b - lr_a).abs()
    lr_diff = lr_diff / (lr_diff.max() + 1e-8)
    tensor_to_pil(lr_diff).save(os.path.join(output_dir, "lr_diff_amplified.png"))
    print(f"Artifacts saved to: {output_dir}")

    return {
        "baseline": (psnr_a, ssim_a, lpips_a),
        "learned": (psnr_b, ssim_b, lpips_b),
        "drift": drift,
    }

if __name__ == "__main__":
    run_experiment(
        image_path="autoencoder/test_images/bici_1237.JPG",
        output_dir="output_saved_2",
        iterations=4000,
        scale=4,
        lr_guidance=0.0,   # set >0 (e.g. 0.1) to keep the learned LR plausible
    )