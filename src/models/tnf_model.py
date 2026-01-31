import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# CNN encoder (US / Thermal)
# -------------------------
class CNNEncoder(nn.Module):
    def __init__(self, in_channels, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# -------------------------
# Tabular encoder (TI-RADS)
# -------------------------
class TabularEncoder(nn.Module):
    def __init__(self, in_dim=5, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, out_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)

# -------------------------
# TNF Model
# -------------------------
class TNFModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.us_encoder = CNNEncoder(1, 128)
        self.th_encoder = CNNEncoder(3, 128)
        self.tab_encoder = TabularEncoder(5, 64)

        self.fusion = nn.Sequential(
            nn.Linear(128 + 128 + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        # Unimodal heads (VERY IMPORTANT)
        self.us_head = nn.Linear(128, num_classes)
        self.th_head = nn.Linear(128, num_classes)
        self.tab_head = nn.Linear(64, num_classes)

    def forward(self, us, th, tab):
        f_us = self.us_encoder(us)
        f_th = self.th_encoder(th)
        f_tab = self.tab_encoder(tab)

        fused = torch.cat([f_us, f_th, f_tab], dim=1)
        out = self.fusion(fused)

        return {
            "fusion": out,
            "us": self.us_head(f_us),
            "thermal": self.th_head(f_th),
            "tab": self.tab_head(f_tab)
        }
