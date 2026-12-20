import pandas as pd
import matplotlib.pyplot as plt
import os

# Load comparison results
df = pd.read_csv("outputs/model_comparison.csv")

os.makedirs("outputs", exist_ok=True)

# Accuracy comparison
plt.figure(figsize=(8, 5))

plt.bar(df["Model"], df["Accuracy (%)"])

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.tight_layout()
plt.savefig("outputs/accuracy_comparison.png")
plt.show()

# F1 score comparison
plt.figure(figsize=(8, 5))

plt.bar(df["Model"], df["F1 Score"])

plt.title("Machine Learning Model F1 Score Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("F1 Score")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("outputs/f1_comparison.png")
plt.show()

print("Performance visualization completed!")
print("Graphs saved in outputs folder.")