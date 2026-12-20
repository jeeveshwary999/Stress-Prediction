import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load extracted ECG and EDA features
df = pd.read_csv("outputs/features.csv")

print("Dataset loaded successfully!")

# Select ECG and EDA features
X = df[
    [
        "ECG_Mean",
        "ECG_Std",
        "ECG_Min",
        "ECG_Max",
        "EDA_Mean",
        "EDA_Std",
        "EDA_Min",
        "EDA_Max"
    ]
]

y = df["Stress_Label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Normalize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)

model.fit(X_train, y_train)

# Predict stress
predictions = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)

print("\nMultimodal Fusion Results")
print("-------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nFusion completed successfully!")