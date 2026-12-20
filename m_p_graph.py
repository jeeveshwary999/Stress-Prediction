import pandas as pd
import matplotlib.pyplot as plt

# Load comparison results
data = pd.read_csv("outputs/final_model_comparison.csv")

metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]

for metric in metrics:

    plt.figure(figsize=(9, 5))

    plt.bar(data["Model"], data[metric])

    plt.title(f"Model Comparison - {metric}")
    plt.xlabel("Machine Learning Algorithms")
    plt.ylabel(metric)

    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(f"outputs/{metric}_comparison.png")

    plt.show()

print("Performance visualization completed!")