from PIL import Image
import os

# cartelle
hrt_dir = "dataset/HR/train"
hrv_dir = "dataset/HR/valid"

lrt_dir = "dataset/LRx4/train"
lrv_dir = "dataset/LRx4/valid"

hrtt_dir = "dataset/test/HR/train"
hrtv_dir = "dataset/test/HR/valid"

lr4tt_dir = "dataset/test/LRx4/train"
lr4tv_dir = "dataset/test/LRx4/valid"

os.makedirs(hrtt_dir, exist_ok=True)
os.makedirs(hrtv_dir, exist_ok=True)
os.makedirs(lr4tt_dir, exist_ok=True)
os.makedirs(lr4tv_dir, exist_ok=True)

scale_factors = {"HR": 4, "LR": 4}

print("Started HR t")
for filename in os.listdir(hrt_dir):
    if filename.endswith((".png", ".jpg", ".jpeg")):
        hr_path = os.path.join(hrt_dir, filename)
        hr_img = Image.open(hr_path)
        w, h = hr_img.size

        # HR
        lr2 = hr_img.resize((w//scale_factors["HR"], h//scale_factors["HR"]), Image.BICUBIC)
        lr2.save(os.path.join(hrtt_dir, filename))
        print(filename)

print("Started HR v")
for filename in os.listdir(hrv_dir):
    if filename.endswith((".png", ".jpg", ".jpeg")):
        hr_path = os.path.join(hrv_dir, filename)
        hr_img = Image.open(hr_path)
        w, h = hr_img.size

        # HR
        lr2 = hr_img.resize((w//scale_factors["HR"], h//scale_factors["HR"]), Image.BICUBIC)
        lr2.save(os.path.join(hrtv_dir, filename))
        print(filename)

print("Started LR4 t")
for filename in os.listdir(lrt_dir):
    if filename.endswith((".png", ".jpg", ".jpeg")):
        hr_path = os.path.join(lrt_dir, filename)
        hr_img = Image.open(hr_path)
        w, h = hr_img.size

        # LR x4
        lr4 = hr_img.resize((w//scale_factors["LR"], h//scale_factors["LR"]), Image.BICUBIC)
        lr4.save(os.path.join(lr4tt_dir, filename))
        print(filename)

print("Started LR4 v")
for filename in os.listdir(lrv_dir):
    if filename.endswith((".png", ".jpg", ".jpeg")):
        hr_path = os.path.join(lrv_dir, filename)
        hr_img = Image.open(hr_path)
        w, h = hr_img.size

        # LR x4
        lr4 = hr_img.resize((w//scale_factors["LR"], h//scale_factors["LR"]), Image.BICUBIC)
        lr4.save(os.path.join(lr4tv_dir, filename))
        print(filename)