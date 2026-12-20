import importlib

import pandas as pd
import matplotlib.pyplot as plt

try:
    shap = importlib.import_module("shap")
except ImportError:
    raise ImportError("The 'shap' package is required. Install it with: pip install shap") from None

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("outputs/features.csv")

# Select features
X = df.drop("Stress_Label", axis=1)
y = df["Stress_Label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

model.fit(X_train, y_train)

# SHAP explanation
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# Feature importance graph
shap.plots.bar(shap_values[:, :, 1], show=False)

plt.title("SHAP Feature Importance for Stress Prediction")
plt.tight_layout()
plt.savefig("outputs/shap_importance.png")
plt.show()

print("SHAP explanation completed!")