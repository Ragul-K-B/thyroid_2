import torch
import numpy as np
from torch.utils.data import DataLoader

from src.datasets.multimodal_dataset import MultimodalDataset
from src.models.tnf_model import TNFModel
from src.evaluate import evaluate_mode

# Load validation IDs
val_ids = np.loadtxt("data/splits/val_ids.txt", dtype=str)

dataset = MultimodalDataset(
    "data/raw/tirads.csv",
    "data/raw/ultrasound",
    "data/raw/thermal",
    val_ids
)

loader = DataLoader(dataset, batch_size=8, shuffle=False)

model = TNFModel()
model.load_state_dict(
    torch.load("results/models/tnf_best.pth", map_location="cpu")
)

modes = ["us", "thermal", "tab", "fusion"]

for mode in modes:
    acc, cm, counts = evaluate_mode(model, loader, mode)

    print("\n==============================")
    print(f"MODE: {mode.upper()}")
    print(f"Accuracy: {acc*100:.2f}%")
    print("Predictions per class:", counts)
    print("Confusion Matrix:")
    print(cm)
