import torch, numpy as np
from torch.utils.data import DataLoader
from src.datasets.multimodal_dataset import MultimodalDataset
from src.models.tnf_model import TNFModel

train_ids = np.loadtxt("data/splits/train_ids.txt", dtype=str)

dataset = MultimodalDataset(
    "data/raw/tirads.csv",
    "data/raw/ultrasound",
    "data/raw/thermal",
    train_ids
)

loader = DataLoader(dataset, batch_size=8, shuffle=True)

model = TNFModel()
optimizer = torch.optim.Adam(
    list(model.us_encoder.parameters()) +
    list(model.us_head.parameters()),
    lr=1e-4
)

loss_fn = torch.nn.CrossEntropyLoss()

model.train()
for epoch in range(15):
    total = 0
    for us, _, _, y in loader:
        logits = model.us_head(model.us_encoder(us))
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()

    print(f"US Epoch {epoch} | Loss {total/len(loader):.4f}")

torch.save(model.us_encoder.state_dict(), "results/models/us_encoder.pth")
print("✅ US encoder saved")
