import pickle
import numpy as np
import pandas as pd

# Load WESAD dataset
file_path = r"C:\Users\jeeve\OneDrive\Documents\stress_prediction\dataset\WESAD\WESAD\S2\S2.pkl"

with open(file_path, "rb") as file:
    data = pickle.load(file, encoding="latin1")

print("Dataset loaded!")

# Extract signals
ecg = data["signal"]["chest"]["ECG"].flatten()
eda = data["signal"]["chest"]["EDA"].flatten()
labels = data["label"].flatten()

# Sampling frequency
fs = 700

# Window size: 60 seconds
window_size = fs * 60

features = []

for start in range(0, len(labels) - window_size + 1, window_size):

    end = start + window_size

    ecg_segment = ecg[start:end]
    eda_segment = eda[start:end]
    label_segment = labels[start:end]

    # Find majority label
    majority_label = np.bincount(label_segment).argmax()

    # Keep baseline and stress only
    if majority_label not in [1, 2]:
        continue

    # Ignore mixed-label windows
    if np.mean(label_segment == majority_label) < 0.8:
        continue

    features.append({
        "ECG_Mean": np.mean(ecg_segment),
        "ECG_Std": np.std(ecg_segment),
        "ECG_Min": np.min(ecg_segment),
        "ECG_Max": np.max(ecg_segment),

        "EDA_Mean": np.mean(eda_segment),
        "EDA_Std": np.std(eda_segment),
        "EDA_Min": np.min(eda_segment),
        "EDA_Max": np.max(eda_segment),

        "Stress_Label": 1 if majority_label == 2 else 0
    })

# Convert to DataFrame
df = pd.DataFrame(features)

# Save extracted features
df.to_csv("outputs/features.csv", index=False)

print("\nFeature extraction completed!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nLabel distribution:")
print(df["Stress_Label"].value_counts())