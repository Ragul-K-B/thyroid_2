import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from scipy.ndimage import gaussian_filter, rotate

# =========================
# CONFIG
# =========================
CSV_PATH = "../data/raw/tirads.csv"
BASE_PATH = "../data/raw/thermal"
IMAGE_SIZE = 64

df = pd.read_csv(CSV_PATH)

label_map = {0: "normal", 1: "benign", 2: "malignant"}
for v in label_map.values():
    os.makedirs(os.path.join(BASE_PATH, v), exist_ok=True)

# =========================
# UTILS
# =========================
def gaussian_2d(x, y, cx, cy, sx, sy):
    return np.exp(-(((x - cx) ** 2) / (2 * sx ** 2) +
                     ((y - cy) ** 2) / (2 * sy ** 2)))

def neck_mask(size):
    x, y = np.meshgrid(np.arange(size), np.arange(size))
    return gaussian_2d(
        x, y,
        cx=size // 2,
        cy=size // 2 + 6,
        sx=18,
        sy=26
    )

def tirads_risk(row):
    # simple risk proxy (paper-safe)
    score = (
        row["composition"] +
        row["echogenicity"] +
        row["shape"] +
        row["margin"] +
        row["calcifications"]
    )
    return score / 10.0  # normalize

# =========================
# THERMAL GENERATOR
# =========================
def generate_thermal(size, label, risk):
    x, y = np.meshgrid(np.arange(size), np.arange(size))
    c = size // 2

    # Background
    image = np.random.normal(32.8, 0.12, (size, size))

    # Neck anatomy
    image += neck_mask(size) * np.random.uniform(0.8, 1.1)

    # Vertical gradient
    image += (y / size) * np.random.uniform(0.4, 0.6)

    # Thyroid lobes
    left = gaussian_2d(x, y, c - 9, c, 6, 8)
    right = gaussian_2d(x, y, c + 9, c, 6, 8)
    base_lobes = left + right

    image += 0.5 * base_lobes

    if label == 1:  # benign
        image += (0.3 + 0.2 * risk) * base_lobes

    elif label == 2:  # malignant
        image += (0.7 + 0.4 * risk) * right  # asymmetric dominance
        image += np.random.normal(0, 0.08 + 0.1 * risk, image.shape)

    # Camera blur
    image = gaussian_filter(image, sigma=1.3)

    # Slight rotation
    image = rotate(image, np.random.uniform(-3, 3),
                    reshape=False, mode="nearest")

    # Clamp realistic skin temperature
    image = np.clip(image, 33.0, 37.5)

    return image

# =========================
# GENERATE DATASET
# =========================
for _, row in df.iterrows():
    pid = row["patient_id"]
    label = row["label"]
    risk = tirads_risk(row)

    img = generate_thermal(IMAGE_SIZE, label, risk)

    out = os.path.join(
        BASE_PATH,
        label_map[label],
        f"{pid}.png"
    )

    plt.imsave(out, img, cmap="inferno")

print("✅ Neck-shaped, TI-RADS-aligned thermal images generated")
