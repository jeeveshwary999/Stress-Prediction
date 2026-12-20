import pickle
import numpy as np

file_path = r"C:\Users\jeeve\OneDrive\Documents\stress_prediction\dataset\WESAD\WESAD\S2\S2.pkl"


with open(file_path, "rb") as file:
    data = pickle.load(file, encoding="latin1")

print("Dataset loaded successfully!")

print("\nDataset keys:")
print(data.keys())

print("\nChest signals:")
print(data["signal"]["chest"].keys())

print("\nWrist signals:")
print(data["signal"]["wrist"].keys())

print("\nStress labels:")
print(np.unique(data["label"], return_counts=True))