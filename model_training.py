import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report

# Load extracted features
df = pd.read_csv("outputs/features.csv")

print("Features loaded successfully!")
print("Dataset shape:", df.shape)

# Separate input and output
X = df.drop("Stress_Label", axis=1)
y = df["Stress_Label"]

# Check labels
print("\nLabel distribution:")
print(y.value_counts())

# Check whether both classes exist
if y.nunique() < 2:
    raise ValueError("Need both baseline and stress samples!")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "SVM": SVC(kernel="rbf"),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

# Train and evaluate
for name, model in models.items():

    print("\n---------------------------")
    print(name)
    print("---------------------------")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))