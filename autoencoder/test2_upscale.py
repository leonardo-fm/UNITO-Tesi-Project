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

def poisson_block_reconstruct(grad_x, grad_y, block_init, corners, L_block, max_iter=100):

    h, w = block_init.shape
    N = h * w

    div = torch.zeros_like(block_init)

    div[:, :-1] += grad_x[:, :-1]
    div[:, 1:]  -= grad_x[:, :-1]

    div[:-1, :] += grad_y[:-1, :]
    div[1:, :]  -= grad_y[:-1, :]

    b = div.reshape(-1).cpu().numpy()
    A = L_block.copy()

    def idx(y, x):
        return y * w + x

    corner_idx = {
        idx(0,0): corners['tl'],
        idx(0,w-1): corners['tr'],
        idx(h-1,0): corners['bl'],
        idx(h-1,w-1): corners['br']
    }

    for k, val in corner_idx.items():
        A[k,:] = 0.0
        A[k,k] = 1.0
        b[k] = val

    u = spsolve(A, b)

    u = torch.from_numpy(u).reshape(h, w)
    return u

    import torch
import torch.nn.functional as F

def gradient_block_reconstruct(grad_x, grad_y, block_init, corners, max_iter=100):
    h, w = block_init.shape

    out = torch.zeros((h, w), dtype=block_init.dtype, device=block_init.device)

    # Coordinate normalizzate all'interno del blocco
    ys = torch.arange(h, dtype=torch.float32, device=block_init.device) / (h-1)
    xs = torch.arange(w, dtype=torch.float32, device=block_init.device) / (w-1)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    # Interpolazione bilineare dei corner per avere un punto di partenza
    top = corners['tl']*(1-grid_x) + corners['tr']*grid_x
    bottom = corners['bl']*(1-grid_x) + corners['br']*grid_x
    base = top*(1-grid_y) + bottom*grid_y  # valore iniziale interpolato dai corner

    # Applica i gradienti come offset rispetto alla posizione del corner più vicino
    # Qui scegliamo il corner in alto a sinistra come riferimento
    dx = grid_x * (w-1)
    dy = grid_y * (h-1)

    out = base + grad_x * dx + grad_y * dy

    return out

def compute_sobel_gradients(img_tensor):
    # img_tensor: [C,H,W]
    C,H,W = img_tensor.shape
    sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)/8.0
    sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)/8.0
    grad_x = F.conv2d(img_tensor.unsqueeze(0), sobel_x.repeat(C,1,1,1), padding=1, groups=C).squeeze(0)
    grad_y = F.conv2d(img_tensor.unsqueeze(0), sobel_y.repeat(C,1,1,1), padding=1, groups=C).squeeze(0)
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

def build_block_laplacian(block_h, block_w):
    """
    Costruisce la matrice Laplaciana 4-neighbor per un blocco HR.
    Restituisce L sparse [N,N], N = block_h*block_w
    """
    N = block_h * block_w
    def idx(i,j): return i*block_w + j

    L = lil_matrix((N,N))
    for i in range(block_h):
        for j in range(block_w):
            p = idx(i,j)
            L[p,p] = 4
            for (ni,nj) in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
                if 0<=ni<block_h and 0<=nj<block_w:
                    q = idx(ni,nj)
                    L[p,q] = -1
    return L.tocsr()  # formato compatibile con cg


def upsample_with_gradient_blockwise(input_path, output_path, scale_factor):
    #img = load_image(input_path)  # [C,H,W]
    img = load_image_luminance(input_path)  # [C,H,W]
    save_image(img, "output_saved/upscale_base_test.png")
    C,H,W = img.shape

    # 1. downscale LR
    H_lr, W_lr = H//scale_factor, W//scale_factor
    img_lr = F.interpolate(img.unsqueeze(0), size=(H_lr,W_lr), mode='bicubic', align_corners=True).squeeze(0)

    # 2. gradiente LR
    grad_lr = compute_sobel_gradients(img_lr)  # [C,H_lr,W_lr,2]
    grad = compute_sobel_gradients(img)  # [C,H,W,2]

    # 3. upsample LR e gradiente
    img_init = F.interpolate(img_lr.unsqueeze(0), size=(H,W), mode='bicubic', align_corners=True).squeeze(0)
    grad_up = torch.zeros((C,H,W,2))
    for c in range(C):
        for k in range(2):
            g = grad_lr[c,:,:,k].unsqueeze(0).unsqueeze(0)
            g_up = F.interpolate(g, size=(H,W), mode='bicubic', align_corners=True)
            grad_up[c,:,:,k] = g_up.squeeze(0).squeeze(0)
    
    grad_up = grad

    # 4. blocchi HR corrispondenti a quadretti LR con blending
    block_h, block_w = scale_factor+1, scale_factor+1  # includiamo pixel agli angoli
    L_block = build_block_laplacian(block_h, block_w)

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

                delta = gradient_block_reconstruct(block_grad_x, block_grad_y, block_init_local, corners, L_block)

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