import pickle
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt

# Load WESAD S2
file_path =  r"C:\Users\jeeve\OneDrive\Documents\stress_prediction\dataset\WESAD\WESAD\S2\S2.pkl"

with open(file_path, "rb") as file:
    data = pickle.load(file, encoding="latin1")

# Extract signals
ecg = data["signal"]["chest"]["ECG"].flatten()
eda = data["signal"]["chest"]["EDA"].flatten()

fs = 700

# ECG bandpass filter: 0.5–40 Hz
ecg_filter = butter(
    4, [0.5, 40],
    btype="bandpass",
    fs=fs,
    output="sos"
)

filtered_ecg = sosfiltfilt(ecg_filter, ecg)

# EDA lowpass filter: 5 Hz
eda_filter = butter(
    4, 5,
    btype="lowpass",
    fs=fs,
    output="sos"
)

filtered_eda = sosfiltfilt(eda_filter, eda)

# Plot ECG
plt.figure(figsize=(12, 5))

plt.subplot(2, 1, 1)
plt.plot(ecg[:3500])
plt.title("Original ECG Signal")

plt.subplot(2, 1, 2)
plt.plot(filtered_ecg[:3500])
plt.title("Filtered ECG Signal")

plt.tight_layout()
plt.savefig("outputs/filtered_ecg.png")
plt.show()

# Plot EDA
plt.figure(figsize=(12, 5))

plt.subplot(2, 1, 1)
plt.plot(eda[:3500])
plt.title("Original EDA Signal")

plt.subplot(2, 1, 2)
plt.plot(filtered_eda[:3500])
plt.title("Filtered EDA Signal")

plt.tight_layout()
plt.savefig("outputs/filtered_eda.png")
plt.show()

print("Signal preprocessing completed!")