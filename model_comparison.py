import pandas as pd

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

# Load dataset
df = pd.read_csv("outputs/multi_subject_features.csv")

# Keep S2 for testing
train_df = df[df["Subject_ID"] != "S2"]
test_df = df[df["Subject_ID"] == "S2"]

features = [
    "ECG_Mean", "ECG_Std", "ECG_Min", "ECG_Max",
    "EDA_Mean", "EDA_Std", "EDA_Min", "EDA_Max"
]

X_train = train_df[features]
y_train = train_df["Stress_Label"]

X_test = test_df[features]
y_test = test_df["Stress_Label"]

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

# Train and evaluate
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "F1 Score": round(f1, 3)
    })

# Display results
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON RESULTS")
print("------------------------")
print(results_df)

# Save results
results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nResults saved successfully!")