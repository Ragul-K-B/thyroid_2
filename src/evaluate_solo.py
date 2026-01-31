import torch
import numpy as np
from collections import Counter
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from src.datasets.multimodal_dataset import MultimodalDataset
from src.models.tnf_model import TNFModel

CLASS_NAMES = ["Normal", "Benign", "Malignant"]

def evaluate_solo(model, loader, mode="us"):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for us, th, tab, y in loader:

            if mode == "us":
                feats = model.us_encoder(us)
                logits = model.us_head(feats)

            elif mode == "thermal":
                feats = model.th_encoder(th)
                logits = model.th_head(feats)

            elif mode == "tab":
                feats = model.tab_encoder(tab)
                logits = model.tab_head(feats)

            else:
                raise ValueError("Invalid mode")

            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean()
    cm = confusion_matrix(all_labels, all_preds)
    counts = Counter(all_preds)

    return acc, cm, counts
