import pandas as pd
import numpy as np
import os

CSV_PATH = "R:\\thyroid_2\data\\raw\\tirads.csv"
SPLIT_DIR = "../../data/splits"

os.makedirs(SPLIT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

patient_ids = df["patient_id"].values
np.random.seed(42)
np.random.shuffle(patient_ids)

n = len(patient_ids)

train_ids = patient_ids[:int(0.7 * n)]
val_ids   = patient_ids[int(0.7 * n):int(0.85 * n)]
test_ids  = patient_ids[int(0.85 * n):]

np.savetxt(os.path.join(SPLIT_DIR, "train_ids.txt"), train_ids, fmt="%s")
np.savetxt(os.path.join(SPLIT_DIR, "val_ids.txt"), val_ids, fmt="%s")
np.savetxt(os.path.join(SPLIT_DIR, "test_ids.txt"), test_ids, fmt="%s")

print("✅ Train / Val / Test splits created")
print(f"Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")
