import pickle
import matplotlib.pyplot as plt

file_path = r"C:\Users\jeeve\OneDrive\Documents\stress_prediction\dataset\WESAD\WESAD\S2\S2.pkl"

with open(file_path, "rb") as file:
 data = pickle.load(file, encoding="latin1")

ecg = data["signal"]["chest"]["ECG"].flatten()
eda = data["signal"]["chest"]["EDA"].flatten()

plt.figure(figsize=(12, 4))
plt.plot(ecg[:1000])
plt.title("ECG Signal")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.show()

plt.figure(figsize=(12, 4))
plt.plot(eda[:1000])
plt.title("EDA Signal")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.show()