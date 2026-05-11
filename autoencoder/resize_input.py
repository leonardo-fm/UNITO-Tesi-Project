from PIL import Image
import os

# cartelle
hr_dir_in =     "../data/test_image/test_image_4k.png" # GT originali
hr_dir_out =    "../data/test_image"                  # GT normalizzate multiplo 16
lr_dir_out =    "../data/test_image"         # LR generate

os.makedirs(hr_dir_out, exist_ok=True)
os.makedirs(lr_dir_out, exist_ok=True)

scale_factor_lr = 2  # rapporto LR/HR
multiple = 16        # multiplo desiderato

print("Processing images...")
for filename in os.listdir(hr_dir_in):
    if filename.endswith((".png", ".jpg", ".jpeg", ".JPG")):
        hr_path = os.path.join(hr_dir_in, filename)
        hr_img = Image.open(hr_path)

        # normalizza GT a multiplo di 16 (prendendo dimensione inferiore)
        w, h = hr_img.size
        w_new = (w // multiple) * multiple
        h_new = (h // multiple) * multiple
        hr_resized = hr_img.crop((0, 0, w_new, h_new))  # crop in alto a sinistra
        hr_resized.save(os.path.join(hr_dir_out, filename))

        # genera LR correttamente scalata
        lr_w, lr_h = w_new // scale_factor_lr, h_new // scale_factor_lr
        lr_img = hr_resized.resize((lr_w, lr_h), Image.NEAREST)
        lr_img.save(os.path.join(lr_dir_out, filename))

        print(f"{filename}: HR {w_new}x{h_new}, LR {lr_w}x{lr_h}")