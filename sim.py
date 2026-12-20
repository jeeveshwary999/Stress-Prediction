import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load multi-subject dataset
df = pd.read_csv("outputs/multi_subject_features.csv")

# Select S2 as unseen test participant
test_subject = "S2"

# Separate training and testing participants
train_df = df[df["Subject_ID"] != test_subject]
test_df = df[df["Subject_ID"] == test_subject]

# Select features
features = [
    "ECG_Mean",
    "ECG_Std",
    "ECG_Min",
    "ECG_Max",
    "EDA_Mean",
    "EDA_Std",
    "EDA_Min",
    "EDA_Max"
]

X_train = train_df[features]
y_train = train_df["Stress_Label"]

X_test = test_df[features]
y_test = test_df["Stress_Label"]

# Train model
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
print("\nSUBJECT-INDEPENDENT EVALUATION")
print("--------------------------------")

print("Training participants:",
      train_df["Subject_ID"].nunique())

print("Testing participant:", test_subject)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nAccuracy:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nEvaluation completed!")