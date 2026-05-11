import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import cnn_model_3 as cnn_model
from skimage.metrics import structural_similarity as ssim_fn
import lpips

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

def run_inference(image_path, output_dir, iterations=500, save_every=20, scale=4, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    hr_target = load_image(image_path).to(device)
    lr_input = downsample(hr_target, scale).to(device)
    final_size = (hr_target.shape[-2], hr_target.shape[-1])

    balancer = LossBalancer(alpha=0.95)
    model = cnn_model.GaussianImplicitUpscaler(hidden_dim=128, final_size=final_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    frames = [] # Qui salviamo i frame in memoria

    print(f"Inizio ottimizzazione...")

    #pred = upscale_bicubical(lr_input, final_size)

    for i in range(iterations + 1):
        optimizer.zero_grad()
        output_dict = model(lr_input)
        pred = output_dict["image"] if isinstance(output_dict, dict) else output_dict
        
        # 1. Calcolo delle singole componenti
        l_mse = F.mse_loss(pred, hr_target)
        l_freq = sobel_loss(pred, hr_target) # Usa la versione logaritmica suggerita prima
        
        # 2. Ottenimento pesi dinamici
        w_mse, w_freq = balancer.get_weights(l_mse, l_freq)
        
        # 3. Loss totale bilanciata
        # Puoi aggiungere un moltiplicatore finale (es. 0.2) per decidere 
        # quanto la frequenza debba effettivamente incidere rispetto alla struttura
        total_loss = (l_mse * w_mse) + (l_freq * w_freq * 0.1) 
        
        total_loss.backward()
        optimizer.step()

        if i % 100 == 0:
            print(f"Iter {i} | W_mse: {w_mse:.2f} | W_freq: {w_freq:.6f} | Loss: {total_loss.item():.6f}")
            frames.append(tensor_to_pil(pred))

    # --- OUTPUT FINALE ---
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
        image_path="../data/test_image/test_image_fhd.png", 
        output_dir="../output_saved", 
        iterations=5000, 
        save_every=250, # Più frequente per una GIF fluida
        scale=4
    )