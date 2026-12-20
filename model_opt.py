import pandas as pd
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold

from sklearn.metrics import accuracy_score, f1_score

# Load improved features
df = pd.read_csv("outputs/improved_features.csv")

features = [
    "ECG_Mean", "ECG_Std", "ECG_Min", "ECG_Max",
    "Heart_Rate", "HRV_SDNN", "HRV_RMSSD",
    "EDA_Mean", "EDA_Std", "EDA_Min", "EDA_Max",
    "EDA_Energy", "EDA_Changes"
]

X = df[features]
y = df["Stress_Label"]
groups = df["Subject_ID"]

# Define parameter combinations
parameters = {
    "n_estimators": [100, 150, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "class_weight": ["balanced"]
}

# Create model
model = RandomForestClassifier(random_state=42)

# Group-based cross-validation
cv = GroupKFold(n_splits=5)

grid_search = GridSearchCV(
    model,
    parameters,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

print("Starting model optimization...")

grid_search.fit(X, y, groups=groups)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(grid_search.best_score_, 3))

# Save results
os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame(grid_search.cv_results_)

results.to_csv(
    "outputs/optimization_results.csv",
    index=False
)

print("\nOptimization completed!")