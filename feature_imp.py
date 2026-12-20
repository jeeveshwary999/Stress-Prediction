import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("outputs/best_stress_model.pkl")

# Load dataset
data = pd.read_csv("outputs/improved_features.csv")

# Get feature names
X = data.drop(columns=["Subject_ID", "Stress_Label"])

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

# Sort features
importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance.to_string(index=False))

# Plot graph
plt.figure(figsize=(10, 6))
plt.barh(importance["Feature"], importance["Importance"])
plt.xlabel("Importance Score")
plt.ylabel("Biosignal Features")
plt.title("Feature Importance for Stress Prediction")
plt.gca().invert_yaxis()
plt.tight_layout()

# Save graph
plt.savefig("outputs/feature_importance.png")
plt.show()

print("\nFeature importance analysis completed!")