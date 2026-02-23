import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
import os
import math
from model import BicubicSR, PixelShuffleSR

print("CUDA disponibile:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))

class PasteOnCanvasOriginalSize:
    def __init__(self, target_w, target_h, fill=0):
        self.target_w = target_w
        self.target_h = target_h
        self.fill = fill

    def resize(self, img):
        w, h = img.size

        # crea canvas nero
        canvas = Image.new("RGB", (self.target_w, self.target_h), color=self.fill)

        # calcola padding per centrare
        diff_w = self.target_w - w
        diff_h = self.target_h - h
        pad_left = math.floor(diff_w / 2)
        pad_top  = math.floor(diff_h / 2)

        # incolla immagine originale sul canvas
        canvas.paste(img, (pad_left, pad_top))

        return canvas

# ====================
# Dataset SR
# ====================
class SRDataset(Dataset):
    def __init__(self, lr_folder, hr_folder):
        super().__init__()
        self.lr_images = sorted([os.path.join(lr_folder, f) for f in os.listdir(lr_folder)])
        self.hr_images = sorted([os.path.join(hr_folder, f) for f in os.listdir(hr_folder)])

        # calcola max width/height
        self.max_w_lr, self.max_h_lr = self._compute_max_dims(self.lr_images)
        self.max_w_hr, self.max_h_hr = self._compute_max_dims(self.hr_images)

        # controllo per avere dimensioni allienate quando facciamo upscale
        if (self.max_w_hr / self.max_w_lr) % 1 != 0:
            self.max_w_hr = self.max_w_lr * 4

        if (self.max_h_hr / self.max_h_lr) % 1 != 0:
            self.max_h_hr = self.max_h_lr * 4

    def _compute_max_dims(self, dataset_path):
        max_w, max_h = 0, 0
        for path in dataset_path:
            w, h = Image.open(path).size
            max_w = max(max_w, w)
            max_h = max(max_h, h)
        return max_w, max_h

    def __len__(self):
        return len(self.lr_images)

    def __getitem__(self, idx):
        lr = Image.open(self.lr_images[idx]).convert("RGB")
        hr = Image.open(self.hr_images[idx]).convert("RGB")

        # trasformazioni LR
        resize_pad_lr = PasteOnCanvasOriginalSize(self.max_w_lr, self.max_h_lr)
        lr = resize_pad_lr.resize(lr)
        lr = transforms.ToTensor()(lr)
        lr = lr * 2.0 - 1.0  # [0,1] -> [-1,1] necessaria per evitare valori fuori scala

        # trasformazioni HR
        resize_pad_hr = PasteOnCanvasOriginalSize(self.max_w_hr, self.max_h_hr)
        hr = resize_pad_hr.resize(hr)
        hr = transforms.ToTensor()(hr)
        hr = hr * 2.0 - 1.0  # [0,1] -> [-1,1]

        return lr, hr

# ====================
# Parametri addestramento
# ====================
lr_folder = "./dataset lite/LRx4/train"   # cartella immagini LR
hr_folder = "./dataset lite/HR/train"   # cartella immagini HR
batch_size = 5
num_epochs = 10
learning_rate = 1e-4

# Dataset e DataLoader
dataset = SRDataset(lr_folder, hr_folder)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Modello, loss, ottimizzatore
device = "cuda" if torch.cuda.is_available() else "cpu"
model = BicubicSR().to(device)
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# ====================
# Loop di training
# ====================
for epoch in range(num_epochs):
    running_loss = 0.0
    for i, (lr_imgs, hr_imgs) in enumerate(loader):
        lr_imgs = lr_imgs.to(device)
        hr_imgs = hr_imgs.to(device)

        optimizer.zero_grad()
        sr_imgs = model(lr_imgs)
        loss = criterion(sr_imgs, hr_imgs)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(loader):.6f}")

# ====================
# Salvataggio modello
# ====================
torch.save(model.state_dict(), "model.pth")
print("Modello salvato: model.pth")