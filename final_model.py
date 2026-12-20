import pandas as pd

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
data = pd.read_csv("outputs/improved_features.csv")

X = data.drop(columns=["Subject_ID", "Stress_Label"])
y = data["Stress_Label"]
groups = data["Subject_ID"]

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        class_weight="balanced",
        random_state=42
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC(class_weight="balanced")
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=42
    )
}

results = []

# LOSO evaluation
for name, model in models.items():

    print("\nEvaluating:", name)

    scores = []

    for subject in groups.unique():

        train = groups != subject
        test = groups == subject

        X_train = X[train]
        X_test = X[test]

        y_train = y[train]
        y_test = y[test]

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        scores.append({
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_test, predictions, zero_division=0
            )
        })

    average = pd.DataFrame(scores).mean()

    results.append({
        "Model": name,
        "Accuracy": average["Accuracy"],
        "Precision": average["Precision"],
        "Recall": average["Recall"],
        "F1_Score": average["F1"]
    })

# Display comparison
comparison = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

# Save results
comparison.to_csv(
    "outputs/final_model_comparison.csv",
    index=False
)

print("\nModel comparison completed!")