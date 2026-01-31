import torch
import numpy as np
from collections import Counter
from sklearn.metrics import confusion_matrix

def evaluate_mode(model, loader, mode="us"):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for us, th, tab, y in loader:

            if mode == "us":
                features = model.us_encoder(us)
                logits = model.us_head(features)

            elif mode == "thermal":
                features = model.th_encoder(th)
                logits = model.th_head(features)

            elif mode == "tab":
                features = model.tab_encoder(tab)
                logits = model.tab_head(features)

            elif mode == "fusion":
                logits = model(us, th, tab)["fusion"]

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
