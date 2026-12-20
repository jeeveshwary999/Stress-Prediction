import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

# Load improved dataset
data = pd.read_csv("outputs/improved_features.csv")

# Separate input and output
X = data.drop(columns=["Subject_ID", "Stress_Label"])
y = data["Stress_Label"]

# Create optimized model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=2,
    class_weight="balanced",
    random_state=42
)

# Train model using all available data
model.fit(X, y)

# Save model
joblib.dump(model, "outputs/best_stress_model.pkl")

print("Optimized model saved successfully!")