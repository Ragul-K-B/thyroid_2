import torch
import numpy as np
import os
import random
from torch.utils.data import DataLoader

from src.datasets.multimodal_dataset import MultimodalDataset
from src.models.tnf_model import TNFModel
from src.utils.losses import tnf_loss
from src.utils.metrics import accuracy

# ---------------- CONFIG ----------------
BATCH_SIZE = 8
EPOCHS = 15
LR = 1e-4
MODALITY_DROPOUT_P = 0.3   # probability to drop a modality

# ---------------- PATHS ----------------
CSV_PATH = "data/raw/tirads.csv"
US_DIR = "data/raw/ultrasound"
TH_DIR = "data/raw/thermal"
SPLIT_DIR = "data/splits"

MODEL_DIR = "results/models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- LOAD SPLITS ----------------
train_ids = np.loadtxt(os.path.join(SPLIT_DIR, "train_ids.txt"), dtype=str)
val_ids   = np.loadtxt(os.path.join(SPLIT_DIR, "val_ids.txt"), dtype=str)

# ---------------- DATASETS ----------------
train_dataset = MultimodalDataset(CSV_PATH, US_DIR, TH_DIR, train_ids)
val_dataset   = MultimodalDataset(CSV_PATH, US_DIR, TH_DIR, val_ids)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- MODEL ----------------
model = TNFModel()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_val_acc = 0.0

# ---------------- VALIDATION ----------------
def validate():
    model.eval()
    acc_sum = 0.0
    batches = 0

    with torch.no_grad():
        for us, th, tab, y in val_loader:
            outputs = model(us, th, tab)
            acc_sum += accuracy(outputs["fusion"], y)
            batches += 1

    model.train()
    return acc_sum / batches

# ---------------- TRAIN ----------------
for epoch in range(EPOCHS):
    total_loss = 0.0

    for us, th, tab, y in train_loader:

        # -------- MODALITY DROPOUT (CRITICAL) --------
        if random.random() < MODALITY_DROPOUT_P:
            th = torch.zeros_like(th)

        if random.random() < MODALITY_DROPOUT_P:
            tab = torch.zeros_like(tab)

        outputs = model(us, th, tab)
        loss = tnf_loss(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    total_loss /= len(train_loader)
    val_acc = validate()

    # -------- SAVE BEST MODEL --------
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(
            model.state_dict(),
            os.path.join(MODEL_DIR, "tnf_best.pth")
        )

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss {total_loss:.4f} | "
        f"Val Acc {val_acc*100:.2f}%"
    )

print(f"\n✅ Best Validation Accuracy: {best_val_acc*100:.2f}%")
