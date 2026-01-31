import torch
import numpy as np
from torch.utils.data import DataLoader

from src.datasets.multimodal_dataset import MultimodalDataset
from src.models.tnf_model import TNFModel
from src.evaluate_solo import evaluate_solo

# ---------------- LOAD DATA ----------------
val_ids = np.loadtxt("data/splits/val_ids.txt", dtype=str)

dataset = MultimodalDataset(
    "data/raw/tirads.csv",
    "data/raw/ultrasound",
    "data/raw/thermal",
    val_ids
)

loader = DataLoader(dataset, batch_size=8, shuffle=False)

# ---------------- LOAD MODEL ----------------
model = TNFModel()

# ⚠️ IMPORTANT: load the correct pretrained encoder
# Choose ONE at a time depending on what you trained

# US-only
model.us_encoder.load_state_dict(torch.load("results/models/us_encoder.pth"))

# Thermal-only
# model.th_encoder.load_state_dict(torch.load("results/models/th_encoder.pth"))

# Tab-only
# model.tab_encoder.load_state_dict(torch.load("results/models/tab_encoder.pth"))

# ---------------- EVALUATE ----------------
modes = ["us", "thermal", "tab"]

for mode in modes:
    acc, cm, counts = evaluate_solo(model, loader, mode)

    print("\n==============================")
    print(f"SOLO MODE: {mode.upper()}")
    print(f"Accuracy: {acc*100:.2f}%")
    print("Predictions per class:", counts)
    print("Confusion Matrix:")
    print(cm)
