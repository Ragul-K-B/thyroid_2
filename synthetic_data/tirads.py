import pandas as pd
import random

data = []

def patient_id(i):
    return f"P_{i:03d}"

# -------- NORMAL (001–100) --------
for i in range(1, 101):
    row = {
        "patient_id": patient_id(i),
        "composition": random.choice([0, 1]),
        "echogenicity": 0,
        "shape": 0,
        "margin": 0,
        "calcifications": 0,
        "label": 0  # Normal
    }
    data.append(row)

# -------- BENIGN (101–200) --------
for i in range(101, 201):
    row = {
        "patient_id": patient_id(i),
        "composition": random.choice([1, 2]),
        "echogenicity": random.choice([0, 1]),
        "shape": 0,
        "margin": random.choice([0, 1]),
        "calcifications": random.choice([0, 1]),
        "label": 1  # Benign
    }
    data.append(row)

# -------- MALIGNANT (201–300) --------
for i in range(201, 301):
    row = {
        "patient_id": patient_id(i),
        "composition": 2,
        "echogenicity": random.choice([1, 2]),
        "shape": 1,
        "margin": 2,
        "calcifications": 2,
        "label": 2  # Malignant
    }
    data.append(row)

# Create DataFrame
df = pd.DataFrame(data)

# Save CSV
df.to_csv("tirads.csv", index=False)

print("✅ TI-RADS synthetic datasets created: tirads.csv")
print(df.head())
