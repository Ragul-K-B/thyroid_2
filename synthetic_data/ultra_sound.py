import cv2
import numpy as np
import pandas as pd
import os
import random
from scipy.ndimage import gaussian_filter

CSV_PATH = "tirads.csv"
BASE_DIR = "../data/raw/ultrasound"
IMG_SIZE = 256

label_map = {0: "normal", 1: "benign", 2: "malignant"}
for v in label_map.values():
    os.makedirs(os.path.join(BASE_DIR, v), exist_ok=True)

df = pd.read_csv(CSV_PATH)

def speckle_noise(img):
    noise = np.random.gamma(shape=2.0, scale=0.5, size=img.shape)
    return img * noise

def depth_attenuation(img):
    h = img.shape[0]
    for i in range(h):
        img[i, :] *= np.exp(-i / h * 2.0)
    return img

def generate_tissue():
    base = np.random.normal(0.6, 0.08, (IMG_SIZE, IMG_SIZE))
    base = gaussian_filter(base, sigma=3)
    return base

def generate_lesion_mask(shape_type):
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    cx = random.randint(80, 180)
    cy = random.randint(80, 180)

    if shape_type == 0:   # wider-than-tall
        ax, ay = random.randint(25, 40), random.randint(15, 25)
    else:                # taller-than-wide
        ax, ay = random.randint(15, 25), random.randint(30, 45)

    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)

    mask = gaussian_filter(mask, sigma=4)  # soft boundary
    return mask

def add_calcifications(img, mask, strength):
    ys, xs = np.where(mask > 0.4)
    for _ in range(strength):
        i = random.randint(0, len(xs) - 1)
        img[ys[i], xs[i]] = 1.0
    return img

for _, row in df.iterrows():
    pid = row["patient_id"]
    label = row["label"]

    echogenicity = row["echogenicity"]
    shape = row["shape"]
    margin = row["margin"]
    calcifications = row["calcifications"]

    # Base tissue
    img = generate_tissue()

    if label != 0:
        mask = generate_lesion_mask(shape)

        # Lesion texture
        lesion = np.random.normal(0.45 if echogenicity > 0 else 0.6,
                                  0.05, img.shape)
        lesion = gaussian_filter(lesion, sigma=2)

        img = img * (1 - mask) + lesion * mask

        if calcifications > 0:
            img = add_calcifications(img, mask, 20 if calcifications == 1 else 50)

    img = depth_attenuation(img)
    img = speckle_noise(img)
    img = gaussian_filter(img, sigma=1)

    img = np.clip(img, 0, 1)
    img = (img * 255).astype(np.uint8)

    out_path = os.path.join(BASE_DIR, label_map[label], f"{pid}.png")
    cv2.imwrite(out_path, img)

print("✅ Realistic synthetic ultrasound images generated")
