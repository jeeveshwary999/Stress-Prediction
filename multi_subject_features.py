import os
import pickle
import numpy as np
import pandas as pd

# Dataset folder
base_path = "dataset/WESAD/WESAD"

# WESAD participants
subjects = [f"S{i}" for i in range(2, 18)]

all_features = []

# Process each participant
for subject in subjects:

    file_path = os.path.join(
        base_path, subject, subject + ".pkl"
    )

    if not os.path.exists(file_path):
        print(subject, "file not found. Skipping.")
        continue

    print("Processing", subject)

    with open(file_path, "rb") as file:
        data = pickle.load(file, encoding="latin1")

    ecg = data["signal"]["chest"]["ECG"].flatten()
    eda = data["signal"]["chest"]["EDA"].flatten()
    labels = data["label"].flatten()

    fs = 700
    window_size = fs * 60

    for start in range(0, len(labels) - window_size + 1, window_size):

        end = start + window_size

        ecg_segment = ecg[start:end]
        eda_segment = eda[start:end]
        label_segment = labels[start:end]

        majority_label = np.bincount(label_segment).argmax()

        if majority_label not in [1, 2]:
            continue

        if np.mean(label_segment == majority_label) < 0.8:
            continue

        all_features.append({
            "Subject_ID": subject,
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

# Save combined dataset
os.makedirs("outputs", exist_ok=True)

df = pd.DataFrame(all_features)

df.to_csv(
    "outputs/multi_subject_features.csv",
    index=False
)

print("\nMulti-subject feature extraction completed!")
print("Dataset shape:", df.shape)

print("\nParticipants:")
print(df["Subject_ID"].value_counts())

print("\nClass distribution:")
print(df["Stress_Label"].value_counts())