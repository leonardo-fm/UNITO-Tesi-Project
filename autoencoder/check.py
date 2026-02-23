import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from model import BicubicSR, PixelShuffleSR

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# carica modello
model = BicubicSR().to(device)
model.load_state_dict(torch.load("models/model64S/model.pth", map_location=device))
model.eval()

# cartelle
input_folder = Path("test_images")
output_folder = Path("test_images")
output_folder.mkdir(exist_ok=True)

# trasformazione input
transform = transforms.ToTensor()

# eliminiamo le immagini vecchie
for img_path in input_folder.glob("*_scaled*.*"):  # tutti i file con _scaled
    img_path.unlink()  # elimina il file

# loop sulle immagini di test
for img_path in input_folder.glob("*.png"):  # o .jpg
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)  # aggiungi batch dimension
    x = x * 2.0 - 1.0  # normalizza come in training

    with torch.no_grad():
        out = model(x)
    
    out = (out + 1.0) / 2.0  # ritorna in [0,1]
    out = torch.clamp(out, 0.0, 1.0)  # sicurezza extra
    out_img = transforms.ToPILImage()(out.squeeze(0).cpu())
    
    # costruisci nuovo nome: originalename_scaled.ext
    stem = img_path.stem  # nome senza estensione
    suffix = img_path.suffix  # estensione con il punto
    new_name = f"{stem}_scaled{suffix}"

    out_img.save(output_folder / new_name)

print("Test completato, immagini salvate in:", output_folder)