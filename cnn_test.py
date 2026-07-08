import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from autoencoder import cnn_model_5 as cnn_model
from skimage.metrics import structural_similarity as ssim_fn
import lpips
from argparse import ArgumentParser, Namespace
from EDSR.src.model.edsr import EDSR as edsr

lpips_fn = lpips.LPIPS(net='vgg').cuda().eval()

def load_image(path):
    img = Image.open(path).convert("RGB")
    return transforms.ToTensor()(img).unsqueeze(0)

def tensor_to_pil(tensor):
    """Converte un tensor in un oggetto PIL Image senza salvarlo."""
    tensor = tensor.detach().clamp(0, 1).cpu().squeeze(0)
    return transforms.ToPILImage()(tensor)

def upscale_bicubical(image, original_size):

    # F.interpolate richiede un batch [B, C, H, W]
    # Aggiungiamo la dimensione batch con unsqueeze(0)
    if len(image.shape) == 3:
        image = image.unsqueeze(0)
        
    # Eseguiamo l'upscale
    # mode='bicubic' è più lento ma produce bordi più morbidi e dettagliati di 'bilinear'
    # align_corners=False è lo standard per evitare shift nei pixel
    upscaled = F.interpolate(
        image, 
        size=original_size, 
        mode='bicubic', 
        align_corners=False
    )
    
    # Rimuoviamo la dimensione batch e torniamo a [C, H, W]
    return upscaled.squeeze(0).clamp(0, 1) # clamp per evitare artefatti fuori range [0,1]

def downsample(img, scale=4):
    h, w = img.shape[-2:]
    return F.interpolate(img, size=(h//scale, w//scale), mode="bilinear", align_corners=False)

def compute_metrics(image, gt):
    # Rimuoviamo la dimensione del batch se presente [1, 3, H, W] -> [3, H, W]
    if image.dim() == 4:
        image = image.squeeze(0)
    if gt.dim() == 4:
        gt = gt.squeeze(0)

    # MSE e PSNR
    mse = torch.mean((image - gt) ** 2)
    psnr = -10.0 * torch.log10(mse)

    # Conversione per skimage: [H, W, C] e CPU numpy
    image_np = image.detach().cpu().permute(1, 2, 0).numpy()
    gt_np = gt.detach().cpu().permute(1, 2, 0).numpy()

    ssim_val = ssim_fn(image_np, gt_np, data_range=1.0, channel_axis=2)

    # LPIPS vuole il batch [1, 3, H, W] e i valori spesso in range [-1, 1]
    # ma molte versioni accettano [0, 1]. Usiamo unsqueeze per sicurezza.
    lpips_val = lpips_fn(image.unsqueeze(0), gt.unsqueeze(0)).item()

    return psnr.item(), ssim_val.item(), lpips_val

def evaluate(image, gt_image):
    psnr, ssim, lpips_val = compute_metrics(image, gt_image)

    print("---- Evaluation Results ----")
    print(f"PSNR: {psnr:.4f}\nSSIM: {ssim:.4f}\nLPIPS: {lpips_val:.4f}")

def frequency_loss(pred, target):
    # Trasformata di Fourier 2D per entrambi
    # Usiamo rfft2 per efficienza (lavora con input reali)
    pred_fft = torch.fft.rfft2(pred, norm="ortho")
    target_fft = torch.fft.rfft2(target, norm="ortho")
    
    # Confrontiamo gli spettri di ampiezza (magnitude)
    # L'ampiezza rappresenta quanto sono forti certe frequenze (dettagli)
    pred_mag = torch.abs(pred_fft)
    target_mag = torch.abs(target_fft)
    
    return F.mse_loss(pred_mag, target_mag)

def sobel_loss(pred, target):
    # Filtri di Sobel per bordi orizzontali e verticali
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1,1,3,3).to(pred.device)
    kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1,1,3,3).to(pred.device)
    
    # Applichiamo ai canali (semplificato mediando i canali)
    p_gray = pred.mean(dim=1, keepdim=True)
    t_gray = target.mean(dim=1, keepdim=True)
    
    edge_p_x = F.conv2d(p_gray, kernel_x, padding=1)
    edge_p_y = F.conv2d(p_gray, kernel_y, padding=1)
    edge_t_x = F.conv2d(t_gray, kernel_x, padding=1)
    edge_t_y = F.conv2d(t_gray, kernel_y, padding=1)
    
    return F.mse_loss(edge_p_x, edge_t_x) + F.mse_loss(edge_p_y, edge_t_y)

def EDSR_upscale(image):
    args = Namespace(n_resblocks=16, n_feats=64, scale=[4], rgb_range=255, n_colors=3, res_scale=1)
    model_edsr = edsr(args).cuda()
    model_edsr.eval()
    state_dict = torch.load("EDSR/weight/edsr_baseline_x4-6b446fab.pt")
    model_edsr.load_state_dict(state_dict, strict=True)

    image = image * 255.0
    result = model_edsr(image)
    result = result / 255.0

    return result

def get_spatial_high_freq_loss_pct(image_su, gt_image, percentage=50, save_img=False):
    if image_su.dim() == 3:
        image_su = image_su.unsqueeze(0)
        gt_image = gt_image.unsqueeze(0)
        
    # 1. Trasformata di Fourier 2D e shift al centro
    fft_su = torch.fft.fftshift(torch.fft.fft2(image_su, dim=(-2, -1)), dim=(-2, -1))
    fft_gt = torch.fft.fftshift(torch.fft.fft2(gt_image, dim=(-2, -1)), dim=(-2, -1))
    
    B, C, H, W = fft_su.shape
    
    # 2. Calcolo del raggio massimo possibile (distanza dal centro al bordo più vicino)
    # Usiamo il lato minore per garantire che il cerchio rimanga dentro lo spettro
    max_radius = min(H, W) // 2
    
    # 3. Conversione della percentuale in raggio effettivo di pixel
    # Se inserisci 50, prenderà il 50% del raggio massimo
    radius = int(max_radius * (percentage / 100.0))
    
    # 4. Creazione della maschera passa-alto circolare
    Y, X = torch.meshgrid(torch.arange(H, device=image_su.device), torch.arange(W, device=image_su.device), indexing='ij')
    dist = torch.sqrt((X - W//2)**2 + (Y - H//2)**2)
    high_pass_mask = (dist > radius).float().unsqueeze(0).unsqueeze(0)
    
    # 5. Applicazione della maschera
    high_fft_su = fft_su * high_pass_mask
    high_fft_gt = fft_gt * high_pass_mask
    
    # 6. Trasformata Inversa per ritornare ai pixel
    high_fft_su_ishift = torch.fft.ifftshift(high_fft_su, dim=(-2, -1))
    high_fft_gt_ishift = torch.fft.ifftshift(high_fft_gt, dim=(-2, -1))
    
    high_freq_img_su = torch.fft.ifft2(high_fft_su_ishift, dim=(-2, -1)).real
    high_freq_img_gt = torch.fft.ifft2(high_fft_gt_ishift, dim=(-2, -1)).real

    if save_img:
        save_image(high_freq_img_gt, "_space_gt")
        save_image(high_freq_img_su, "_space_su")
    
    # 7. Calcolo della loss
    #return F.l1_loss(high_freq_img_su, high_freq_img_gt)
    return F.mse_loss(high_freq_img_su, high_freq_img_gt)

class LossBalancer:
    def __init__(self, alpha=0.9):
        self.alpha = alpha  # Fattore di smoothing per la media mobile
        self.running_mse = None
        self.running_freq = None

    def get_weights(self, mse_val, freq_val):
        # Inizializzazione al primo step
        if self.running_mse is None:
            self.running_mse = mse_val.item()
            self.running_freq = freq_val.item()
        else:
            # Aggiornamento media mobile
            self.running_mse = self.alpha * self.running_mse + (1 - self.alpha) * mse_val.item()
            self.running_freq = self.alpha * self.running_freq + (1 - self.alpha) * freq_val.item()

        # Calcolo pesi: vogliamo che w_mse * running_mse == w_freq * running_freq
        # Fissiamo il peso della MSE a 1.0 e adattiamo la frequenza
        w_mse = 1.0
        w_freq = self.running_mse / (self.running_freq + 1e-8)
        
        return w_mse, w_freq

def run_inference(image_path, output_dir, iterations=500, scale=4, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    hr_target = load_image(image_path).to(device)
    lr_input = downsample(hr_target, scale).to(device)
    final_size = (hr_target.shape[-2], hr_target.shape[-1])

    #model = cnn_model.GaussianImplicitUpscaler(hidden_dim=64, final_size=final_size).to(device)
    model = cnn_model.EndToEndCNNUpscaler(hidden_dim=64, final_size=final_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    frames = [] # Qui salviamo i frame in memoria

    print(f"Inizio ottimizzazione...")

    pred = upscale_bicubical(lr_input, final_size)
    #pred = EDSR_upscale(lr_input)
    #pred = upscale_bicubical(pred, final_size)
    
    #for i in range(iterations + 1):
    #    optimizer.zero_grad()
    #    output_dict = model(lr_input)
    #    pred = output_dict["image"] if isinstance(output_dict, dict) else output_dict
    #    
    #    l_mse = F.mse_loss(pred, hr_target)
    #    loss_spatial = get_spatial_high_freq_loss_pct(pred, hr_target, percentage=20)
#
    #    lamda = 0.25
    #    total_loss = (l_mse * lamda) + (loss_spatial * (1 - lamda))
    #    
    #    total_loss.backward()
    #    optimizer.step()
    #
    #    if i % (iterations // 10) == 0:
    #        print(f"Iter {i} | Loss: {total_loss.item():.6f}")
    #        frames.append(tensor_to_pil(pred))
#
    ## --- FINE CICLO DI OTTIMIZZAZIONE ---
    #
    ## Sgancia le variabili dal grafo computazionale e svuota la cache di memoria
    #pred = pred.detach()
    #hr_target = hr_target.detach()
    #optimizer.zero_grad(set_to_none=True)
    #torch.cuda.empty_cache()

    # --- OUTPUT FINALE ---
    # Disabilita il tracciamento dei gradienti per ridurre l'uso di VRAM durante la valutazione
    with torch.no_grad():
        evaluate(pred, hr_target)
    
    # 1. Salva la GIF completa
    if frames:
        gif_path = os.path.join(output_dir, "cnn_training_evolution.gif")
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=100, # 100ms per frame
            loop=0
        )
        print(f"GIF salvata: {gif_path}")

    # 2. Salva l'ultima immagine (il risultato finale dell'addestramento)
    final_img_path = os.path.join(output_dir, "cnn_final_result.png")
    tensor_to_pil(pred).save(final_img_path)
    print(f"Immagine finale salvata: {final_img_path}")

if __name__ == "__main__":
    run_inference(
        image_path="autoencoder/test_images/bici_1237.JPG", 
        output_dir="output_saved", 
        iterations=4000,
        scale=8
    )