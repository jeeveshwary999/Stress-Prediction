import os
import pickle
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt, find_peaks

# Dataset location
base_path = "dataset/WESAD/WESAD"

subjects = [f"S{i}" for i in range(2, 18)]

fs = 700
window_size = fs * 60

all_features = []

# Process participants
for subject in subjects:

    file_path = os.path.join(
        base_path, subject, subject + ".pkl"
    )

    if not os.path.exists(file_path):
        print(subject, "not found. Skipping.")
        continue

    print("Processing:", subject)

    with open(file_path, "rb") as file:
        data = pickle.load(file, encoding="latin1")

    ecg = data["signal"]["chest"]["ECG"].flatten()
    eda = data["signal"]["chest"]["EDA"].flatten()
    labels = data["label"].flatten()

    # Filter ECG
    ecg_filter = butter(
        4, [0.5, 40],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    filtered_ecg = sosfiltfilt(ecg_filter, ecg)

    # Filter EDA
    eda_filter = butter(
        4, 1,
        btype="lowpass",
        fs=fs,
        output="sos"
    )

    filtered_eda = sosfiltfilt(eda_filter, eda)

    # Extract features in 60-second windows
    for start in range(
        0, len(labels) - window_size + 1, window_size
    ):

        end = start + window_size

        ecg_segment = filtered_ecg[start:end]
        eda_segment = filtered_eda[start:end]
        label_segment = labels[start:end]

        majority_label = np.bincount(
            label_segment
        ).argmax()

        if majority_label not in [1, 2]:
            continue

        if np.mean(
            label_segment == majority_label
        ) < 0.8:
            continue

        # Detect ECG peaks
        peaks, _ = find_peaks(
            ecg_segment,
            distance=int(0.3 * fs),
            prominence=np.std(ecg_segment) * 0.5
        )

        # Calculate HRV
        rr_intervals = np.diff(peaks) / fs * 1000

        if len(rr_intervals) >= 2:

            heart_rate = 60000 / np.mean(rr_intervals)

            sdnn = np.std(rr_intervals)

            rmssd = np.sqrt(
                np.mean(np.diff(rr_intervals) ** 2)
            )

        else:
            heart_rate = np.nan
            sdnn = np.nan
            rmssd = np.nan

        # ECG features
        ecg_mean = np.mean(ecg_segment)
        ecg_std = np.std(ecg_segment)

        # EDA features
        eda_mean = np.mean(eda_segment)
        eda_std = np.std(eda_segment)

        eda_energy = np.mean(eda_segment ** 2)

        eda_changes = np.mean(
            np.abs(np.diff(eda_segment))
        )

        all_features.append({

            "Subject_ID": subject,

            "ECG_Mean": ecg_mean,
            "ECG_Std": ecg_std,
            "ECG_Min": np.min(ecg_segment),
            "ECG_Max": np.max(ecg_segment),

            "Heart_Rate": heart_rate,
            "HRV_SDNN": sdnn,
            "HRV_RMSSD": rmssd,

            "EDA_Mean": eda_mean,
            "EDA_Std": eda_std,
            "EDA_Min": np.min(eda_segment),
            "EDA_Max": np.max(eda_segment),

            "EDA_Energy": eda_energy,
            "EDA_Changes": eda_changes,

            "Stress_Label": 1 if majority_label == 2 else 0
        })

# Save results
os.makedirs("outputs", exist_ok=True)

df = pd.DataFrame(all_features)

df.to_csv(
    "outputs/improved_features.csv",
    index=False
)

print("\nImproved Feature Extraction Completed!")

print("Dataset shape:", df.shape)

print("\nExtracted features:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df["Stress_Label"].value_counts())