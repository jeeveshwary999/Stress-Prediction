import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
data = pd.read_csv("outputs/improved_features.csv")

X = data.drop(columns=["Subject_ID", "Stress_Label"])
y = data["Stress_Label"]
groups = data["Subject_ID"]

results = []

# Get all participants
subjects = groups.unique()

for subject in subjects:

    print("Testing participant:", subject)

    train_index = groups != subject
    test_index = groups == subject

    X_train = X[train_index]
    X_test = X[test_index]

    y_train = y[train_index]
    y_test = y[test_index]

    # Optimized Random Forest
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results.append({
        "Subject": subject,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_test, predictions, zero_division=0
        )
    })

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/final_loso_results.csv",
    index=False
)

print("\nIndividual Participant Results:")
print(results_df.to_string(index=False))

print("\nAverage Performance:")
print(results_df[["Accuracy", "Precision", "Recall", "F1_Score"]].mean())

print("\nFinal LOSO Evaluation Completed!")