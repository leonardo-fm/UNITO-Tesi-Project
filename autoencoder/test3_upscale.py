import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from scipy.sparse import diags, csr_matrix, lil_matrix
from scipy.sparse.linalg import cg, spsolve
import numpy as np
import compare_metrics as cm

# -------------------------------
# Funzioni ausiliarie
# -------------------------------

def hermite_block_reconstruct(grad_x, grad_y, block_init, corners):
    h, w = block_init.shape
    device = block_init.device

    u = torch.linspace(0,1,w, device=device)
    v = torch.linspace(0,1,h, device=device)

    # base polinomiale
    U = torch.stack([u**3, u**2, u, torch.ones_like(u)], dim=1)   # [w,4]
    V = torch.stack([v**3, v**2, v, torch.ones_like(v)], dim=1)   # [h,4]

    # matrice di Hermite
    H = torch.tensor([
        [ 2,-2, 1, 1],
        [-3, 3,-2,-1],
        [ 0, 0, 1, 0],
        [ 1, 0, 0, 0]
    ], dtype=block_init.dtype, device=device)

    # valori ai vertici
    f00 = corners['tl']
    f10 = corners['tr']
    f01 = corners['bl']
    f11 = corners['br']

    fx00 = grad_x[0,0].item()
    fx10 = grad_x[0,-1].item()
    fx01 = grad_x[-1,0].item()
    fx11 = grad_x[-1,-1].item()

    fy00 = grad_y[0,0].item()
    fy10 = grad_y[0,-1].item()
    fy01 = grad_y[-1,0].item()
    fy11 = grad_y[-1,-1].item()

    kernel = torch.tensor([[1,0,-1]], dtype=grad_x.dtype, device=grad_x.device) / 2.0
    kernel = kernel.view(1,1,1,3)

    grad_x_t = grad_x.unsqueeze(0).unsqueeze(0)
    fxy = F.conv2d(grad_x_t, kernel.transpose(2,3), padding=(1,0)).squeeze()

    fxy00 = fxy[0,0]
    fxy10 = fxy[0,-1]
    fxy01 = fxy[-1,0]
    fxy11 = fxy[-1,-1]

    # matrice geometrica intuitiva
    G = torch.tensor([
        [f00, f01, fy00, fy01],
        [f10, f11, fy10, fy11],
        [fx00, fx01, fxy00, fxy01],
        [fx10, fx11, fxy10, fxy11]
    ], dtype=block_init.dtype, device=device)

    surface = torch.zeros((h,w), device=device)

    for i in range(h):
        for j in range(w):
            surface[i,j] = U[j] @ H @ G @ H.T @ V[i]

    return surface

def compute_sobel_gradients(img_tensor):
    # img_tensor: [C,H,W]
    C,H,W = img_tensor.shape
    sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)/8.0
    sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)/8.0
    grad_x = F.conv2d(img_tensor.unsqueeze(0), sobel_x.repeat(C,1,1,1), padding=1, groups=C).squeeze(0)
    grad_y = F.conv2d(img_tensor.unsqueeze(0), sobel_y.repeat(C,1,1,1), padding=1, groups=C).squeeze(0)
    return torch.stack([grad_x, grad_y], dim=-1)  # [C,H,W,2]

def compute_central_gradients(img_tensor, kernel_size=5):
    C,H,W = img_tensor.shape
    device = img_tensor.device
    img = img_tensor.unsqueeze(0)  # [1,C,H,W]

    # costruzione kernel separabile per differenze centrali
    k = torch.arange(-(kernel_size//2), kernel_size//2 + 1, dtype=torch.float32, device=device)
    k = k / (kernel_size//2)  # normalizzazione [-1,1]
    kx = k.view(1,1,1,-1)     # [1,1,1,K]
    ky = k.view(1,1,-1,1)     # [1,1,K,1]

    # derivata lungo x: conv2d con kernel orizzontale
    grad_x = F.conv2d(img, kx.repeat(C,1,1,1), padding=(0,kernel_size//2), groups=C)
    # derivata lungo y: conv2d con kernel verticale
    grad_y = F.conv2d(img, ky.repeat(C,1,1,1), padding=(kernel_size//2,0), groups=C)

    grad_x = grad_x.squeeze(0)
    grad_y = grad_y.squeeze(0)

    return torch.stack([grad_x, grad_y], dim=-1)  # [C,H,W,2]

def load_image(path):
    img = Image.open(path).convert('RGB')
    transform = transforms.ToTensor()  # [C,H,W] in [0,1]
    return transform(img)

def load_image_luminance(path):
    img = Image.open(path).convert('RGB')
    transform = transforms.ToTensor()  # [C,H,W] in [0,1]
    img_tensor = transform(img)
    # converte in luminanza
    luminance = 0.299*img_tensor[0] + 0.587*img_tensor[1] + 0.114*img_tensor[2]  # [H,W]
    return luminance.unsqueeze(0)  # [1,H,W], canale singolo

def save_image(tensor, path):
    tensor = torch.clamp(tensor, 0, 1)
    img = transforms.ToPILImage()(tensor)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)

def upsample_with_gradient_blockwise(input_path, output_path, scale_factor):
    #img = load_image(input_path)  # [C,H,W]
    img = load_image_luminance(input_path)  # [C,H,W]
    save_image(img, "output_saved/upscale_base_test.png")
    C,H,W = img.shape

    # 1. downscale LR
    H_lr, W_lr = H//scale_factor, W//scale_factor
    img_lr = F.interpolate(img.unsqueeze(0), size=(H_lr,W_lr), mode='bicubic', align_corners=True).squeeze(0)

    img_hr_bic = F.interpolate(img_lr.unsqueeze(0), size=(H,W), mode='bicubic', align_corners=True).squeeze(0)
    save_image(img_hr_bic, "output_saved/upscale_test_bic.png")
    cm.compare(input_path, "output_saved/upscale_test_bic.png")

    # 2. gradiente LR
    grad_lr = compute_central_gradients(img_lr)  # [C,H_lr,W_lr,2]

    # 3. upsample LR e gradiente
    img_init = F.interpolate(img_lr.unsqueeze(0), size=(H,W), mode='bicubic', align_corners=True).squeeze(0)
    grad_up = torch.zeros((C,H,W,2))
    for c in range(C):
        for k in range(2):
            g = grad_lr[c,:,:,k].unsqueeze(0).unsqueeze(0)
            g_up = F.interpolate(g, size=(H,W), mode='bicubic', align_corners=True)
            grad_up[c,:,:,k] = g_up.squeeze(0).squeeze(0)
    
    # 4. blocchi HR corrispondenti a quadretti LR con blending
    block_h, block_w = scale_factor+1, scale_factor+1  # includiamo pixel agli angoli

    img_out = torch.zeros_like(img_init)
    weight = torch.zeros_like(img_init)

    for c in range(C):
        for i in range(H_lr-1):
            for j in range(W_lr-1):
                # coordinate HR del blocco
                hi0, hi1 = i*scale_factor, (i+1)*scale_factor+1
                hj0, hj1 = j*scale_factor, (j+1)*scale_factor+1

                block_grad_x = grad_up[c,hi0:hi1,hj0:hj1,0]
                block_grad_y = grad_up[c,hi0:hi1,hj0:hj1,1]
                block_init_local = img_init[c,hi0:hi1,hj0:hj1]

                corners = {
                    'tl': img_lr[c,i,j].item(),
                    'tr': img_lr[c,i,j+1].item(),
                    'bl': img_lr[c,i+1,j].item(),
                    'br': img_lr[c,i+1,j+1].item()
                }

                delta = hermite_block_reconstruct(block_grad_x, block_grad_y, block_init_local, corners)

                # somma nel tensore finale e aggiorna weight per la media
                img_out[c,hi0:hi1,hj0:hj1] += delta
                weight[c,hi0:hi1,hj0:hj1] += 1.0

    # media dei contributi sovrapposti
    img_out /= weight
    img_out = torch.clamp(img_out, 0, 1)
    save_image(img_out, output_path)
    print(f"Immagine salvata in {output_path}")

    cm.compare(input_path, output_path)

input_path = "data/bicycle/images_8/images/DSC8679.JPG"
output_path = "output_saved/upscale_test.png"
upsample_with_gradient_blockwise(input_path, output_path, 2)