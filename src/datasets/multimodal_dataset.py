import torch
from torch.utils.data import Dataset
import pandas as pd
import cv2
import os

class MultimodalDataset(Dataset):
    def __init__(self, csv_path, us_dir, th_dir, id_list):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["patient_id"].isin(id_list)]
        self.us_dir = us_dir
        self.th_dir = th_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = row["patient_id"]
        label = int(row["label"])

        us_path = os.path.join(self.us_dir, ["normal", "benign", "malignant"][label], f"{pid}.png")
        th_path = os.path.join(self.th_dir, ["normal", "benign", "malignant"][label], f"{pid}.png")

        us = cv2.imread(us_path, cv2.IMREAD_GRAYSCALE)
        th = cv2.imread(th_path)

        us = torch.tensor(us, dtype=torch.float32).unsqueeze(0) / 255.0
        th = torch.tensor(th, dtype=torch.float32).permute(2, 0, 1) / 255.0

        tab_values = row[
            ["composition", "echogenicity", "shape", "margin", "calcifications"]
        ].astype(float).values

        tab = torch.tensor(tab_values, dtype=torch.float32)

        return us, th, tab, label

