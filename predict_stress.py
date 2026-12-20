import pandas as pd
import joblib

# Load trained model
model = joblib.load("outputs/best_stress_model.pkl")

# Load dataset to get feature names
data = pd.read_csv("outputs/improved_features.csv")

# Select one sample for demonstration
sample = data.drop(
    columns=["Subject_ID", "Stress_Label"]
).iloc[[0]]

# Predict stress condition
prediction = model.predict(sample)

print("Stress Prediction Result:")

if prediction[0] == 0:
    print("Baseline (No Stress)")
elif prediction[0] == 1:
    print("Stress Detected")