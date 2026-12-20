import os
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import accuracy_score, f1_score

# Load improved dataset
df = pd.read_csv("outputs/improved_features.csv")

features = [
    "ECG_Mean",
    "ECG_Std",
    "ECG_Min",
    "ECG_Max",
    "Heart_Rate",
    "HRV_SDNN",
    "HRV_RMSSD",
    "EDA_Mean",
    "EDA_Std",
    "EDA_Min",
    "EDA_Max",
    "EDA_Energy",
    "EDA_Changes"
]

# Define models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC(class_weight="balanced")
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

subjects = df["Subject_ID"].unique()

# LOSO evaluation
for subject in subjects:

    train_df = df[df["Subject_ID"] != subject]
    test_df = df[df["Subject_ID"] == subject]

    X_train = train_df[features]
    y_train = train_df["Stress_Label"]

    X_test = test_df[features]
    y_test = test_df["Stress_Label"]

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        f1 = f1_score(
            y_test, predictions,
            zero_division=0
        )

        results.append({
            "Subject": subject,
            "Model": name,
            "Accuracy": round(accuracy * 100, 2),
            "F1_Score": round(f1, 3)
        })

        print(
            subject, "|", name,
            "| Accuracy:", round(accuracy * 100, 2),
            "| F1:", round(f1, 3)
        )

# Create results table
results_df = pd.DataFrame(results)

# Calculate average performance
summary = results_df.groupby("Model").agg({
    "Accuracy": "mean",
    "F1_Score": "mean"
}).reset_index()

summary["Accuracy"] = summary["Accuracy"].round(2)
summary["F1_Score"] = summary["F1_Score"].round(3)

# Save results
os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/advanced_model_results.csv",
    index=False
)

summary.to_csv(
    "outputs/advanced_model_summary.csv",
    index=False
)

print("\n===== FINAL MODEL COMPARISON =====")

print(summary)

print("\nResults saved successfully!")