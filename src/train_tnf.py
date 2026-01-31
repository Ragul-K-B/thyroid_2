import torch, numpy as np, random
from torch.utils.data import DataLoader
from src.datasets.multimodal_dataset import MultimodalDataset
from src.models.tnf_model import TNFModel
from src.utils.losses import tnf_loss
from src.utils.metrics import accuracy

train_ids = np.loadtxt("data/splits/train_ids.txt", dtype=str)
val_ids   = np.loadtxt("data/splits/val_ids.txt", dtype=str)

train_ds = MultimodalDataset("data/raw/tirads.csv",
                             "data/raw/ultrasound",
                             "data/raw/thermal",
                             train_ids)

val_ds = MultimodalDataset("data/raw/tirads.csv",
                           "data/raw/ultrasound",
                           "data/raw/thermal",
                           val_ids)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=8, shuffle=False)

model = TNFModel()

# 🔥 LOAD PRETRAINED ENCODERS
model.us_encoder.load_state_dict(torch.load("results/models/us_encoder.pth"))
model.th_encoder.load_state_dict(torch.load("results/models/th_encoder.pth"))
model.tab_encoder.load_state_dict(torch.load("results/models/tab_encoder.pth"))

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

def validate():
    model.eval()
    accs = []
    with torch.no_grad():
        for us, th, tab, y in val_loader:
            out = model(us, th, tab)["fusion"]
            accs.append(accuracy(out, y))
    model.train()
    return sum(accs) / len(accs)

for epoch in range(20):
    for us, th, tab, y in train_loader:

        # 🔥 cross-modal noise
        if random.random() < 0.25:
            idx = torch.randperm(th.size(0))
            th = th[idx]

        out = model(us, th, tab)
        loss = tnf_loss(out, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"TNF Epoch {epoch} | Val Acc {validate()*100:.2f}%")

torch.save(model.state_dict(), "results/models/tnf_final.pth")
print("✅ TNF training completed")
