import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

# Load improved features
df = pd.read_csv("outputs/improved_features.csv")

features = [
    "ECG_Mean", "ECG_Std", "ECG_Min", "ECG_Max",
    "Heart_Rate", "HRV_SDNN", "HRV_RMSSD",
    "EDA_Mean", "EDA_Std", "EDA_Min", "EDA_Max",
    "EDA_Energy", "EDA_Changes"
]

results = []

subjects = df["Subject_ID"].unique()

for subject in subjects:

    train_df = df[df["Subject_ID"] != subject]
    test_df = df[df["Subject_ID"] == subject]

    X_train = train_df[features]
    y_train = train_df["Stress_Label"]

    X_test = test_df[features]
    y_test = test_df["Stress_Label"]

    # Normalize features
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train model
    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Subject": subject,
        "Accuracy": round(accuracy * 100, 2),
        "F1_Score": round(f1, 3)
    })

    print(
        subject,
        "Accuracy:", round(accuracy * 100, 2),
        "F1:", round(f1, 3)
    )

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/loso_results.csv",
    index=False
)

print("\nLOSO EVALUATION COMPLETED")

print("\nAverage Accuracy:",
      round(results_df["Accuracy"].mean(), 2), "%")

print("Average F1 Score:",
      round(results_df["F1_Score"].mean(), 3))