import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Load features
df = pd.read_csv("outputs/features.csv")

X = df.drop("Stress_Label", axis=1)
y = df["Stress_Label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train personalized model
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)



model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Personalized Stress Prediction")
print("--------------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nPersonalized model completed!")