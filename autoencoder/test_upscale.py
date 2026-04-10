import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import cg
import numpy as np
import compare_metrics as cm

# -------------------------------
# Funzioni ausiliarie
# -------------------------------

def load_image(path):
    img = Image.open(path).convert('RGB')
    transform = transforms.ToTensor()  # [C,H,W] in [0,1]
    return transform(img)

def save_image(tensor, path):
    tensor = torch.clamp(tensor, 0, 1)
    img = transforms.ToPILImage()(tensor)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)

def compute_sobel_gradients(img_tensor):
    # img_tensor: [C,H,W]
    C,H,W = img_tensor.shape
    sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)/8.0
    sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)/8.0
    grad_x = F.conv2d(img_tensor.unsqueeze(0), sobel_x.repeat(C,1,1,1), padding=1, groups=C).squeeze(0)
    grad_y = F.conv2d(img_tensor.unsqueeze(0), sobel_y.repeat(C,1,1,1), padding=1, groups=C).squeeze(0)
    return torch.stack([grad_x, grad_y], dim=-1)  # [C,H,W,2]

def upsample_tensor(tensor, H_new, W_new):
    # tensor: [C,H,W] or [H,W,2]
    if tensor.ndim == 3:
        t = tensor.unsqueeze(0)  # [1,C,H,W]
        up = F.interpolate(t, size=(H_new,W_new), mode='bicubic', align_corners=True).squeeze(0)
    elif tensor.ndim == 3 and tensor.shape[-1] == 2:
        # reshape [H,W,2] -> [2,H,W]
        t = tensor.permute(2,0,1).unsqueeze(0)
        up = F.interpolate(t, size=(H_new,W_new), mode='bicubic', align_corners=True).squeeze(0).permute(1,2,0)
    elif tensor.ndim == 4 and tensor.shape[-1] == 2:
        # [H,W,2] case
        t = tensor.permute(2,0,1).unsqueeze(0)
        up = F.interpolate(t, size=(H_new,W_new), mode='bicubic', align_corners=True).squeeze(0).permute(1,2,0)
    return up

def poisson_reconstruct(grad_x, grad_y, img_init, max_iter=200):
    # risolve il problema di Poisson per un singolo canale
    H,W = img_init.shape
    N = H*W
    # costruisco differenze finite 2D
    def laplacian_matrix(H,W):
        # matrice diagonale
        main_diag = np.ones(N)*4
        off_diag = np.ones(N-1)*-1
        off_diag_h = np.ones(N-W)*-1

        diagonals = [main_diag, off_diag, off_diag, off_diag_h, off_diag_h]
        offsets = [0, -1, 1, -W, W]
        # correzione per bordi orizzontali
        for i in range(1,H):
            diagonals[1][i*W] = 0
            diagonals[2][i*W-1] = 0
        return csr_matrix(diags(diagonals, offsets, shape=(N,N)))

    L = laplacian_matrix(H,W)

    # div(grad) come vettore
    div = np.zeros(N)
    grad_x = grad_x.numpy()
    grad_y = grad_y.numpy()
    div = np.zeros_like(img_init.numpy().flatten())
    for i in range(H):
        for j in range(W):
            idx = i*W+j
            gx = grad_x[i,j]
            gy = grad_y[i,j]
            gxm = grad_x[i,j-1] if j>0 else 0
            gym = grad_y[i-1,j] if i>0 else 0
            div[idx] = (gx - gxm) + (gy - gym)

    b = div
    # uso il pixel in alto a sinistra come condizione al contorno
    b[0] = img_init[0,0].item()
    x, info = cg(L, b, maxiter=max_iter)
    return torch.tensor(x.reshape(H,W), dtype=torch.float32)

# -------------------------------
# Pipeline principale
# -------------------------------

def upsample_with_gradient(input_path, output_path, scale_factor):
    img = load_image(input_path)  # [C,H,W]
    C,H,W = img.shape

    # 1. downscale di scale_factor
    H_lr, W_lr = H//scale_factor, W//scale_factor
    img_lr = F.interpolate(img.unsqueeze(0), size=(H_lr,W_lr), mode='bicubic', align_corners=True).squeeze(0)

    img_lr_bic = F.interpolate(img_lr.unsqueeze(0), size=(H,W), mode='bicubic', align_corners=True).squeeze(0)
    save_image(img_lr_bic, "output_saved/upscale_test_bic.png")
    cm.compare(input_path, "output_saved/upscale_test_bic.png")

    # 2. calcolo gradiente LR
    grad_lr = compute_sobel_gradients(img_lr)  # [C,H_lr,W_lr,2]

    # 3. upsample LR e gradiente a dimensione originale
    img_init = F.interpolate(img_lr.unsqueeze(0), size=(H,W), mode='bicubic', align_corners=True).squeeze(0)
    grad_up = torch.zeros((C,H,W,2))
    for c in range(C):
        for k in range(2):  # x e y
            g = grad_lr[c,:,:,k].unsqueeze(0).unsqueeze(0)  # [1,1,H_lr,W_lr]
            g_up = F.interpolate(g, size=(H,W), mode='bicubic', align_corners=True)
            grad_up[c,:,:,k] = g_up.squeeze(0).squeeze(0)
    scale_factor = 0.3  # regolabile: più piccolo = meno esposizione
    grad_up = grad_up * scale_factor

    # 4. minimizzazione Poisson per ogni canale (solo variazioni)
    img_out = torch.zeros_like(img)

    for c in range(C):
        # ricostruisce le variazioni locali dai gradienti
        delta = poisson_reconstruct(grad_up[c,:,:,0], grad_up[c,:,:,1], torch.zeros_like(img_init[c]))
        # somma le variazioni all'immagine interpolata
        img_out[c] = img_init[c] + delta

    # clamp finale per sicurezza
    img_out = torch.clamp(img_out, 0, 1)
    alpha = 0.6  # peso dell'immagine ricostruita
    img_out = torch.clamp((1-alpha)*img_init + alpha*(img_init + delta), 0, 1)

    # 5. salva immagine
    save_image(img_out, output_path)
    print(f"Immagine salvata in {output_path}")

    cm.compare(input_path, output_path)

# -------------------------------
# Esempio d'uso
# -------------------------------

input_path = "data/bicycle/images_8/images/DSC8679.JPG"
output_path = "output_saved/upscale_test.png"
upsample_with_gradient(input_path, output_path, 4)