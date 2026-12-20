import pandas as pd

# Load improved dataset
data = pd.read_csv("outputs/improved_features.csv")

# Select important ECG and HRV features
features = [
    "Heart_Rate",
    "HRV_SDNN",
    "HRV_RMSSD",
    "ECG_Mean",
    "ECG_Std"
]

print("\nECG and HRV Feature Validation")
print("--------------------------------")

for feature in features:
    print(f"\n{feature}")
    print("Minimum:", data[feature].min())
    print("Maximum:", data[feature].max())
    print("Mean:", data[feature].mean())
    print("Missing values:", data[feature].isnull().sum())

# Check invalid values
print("\nInvalid value counts:")

print("Heart rate <= 0:",
      (data["Heart_Rate"] <= 0).sum())

print("Negative HRV SDNN:",
      (data["HRV_SDNN"] < 0).sum())

print("Negative HRV RMSSD:",
      (data["HRV_RMSSD"] < 0).sum())

print("\nFeature validation completed!")