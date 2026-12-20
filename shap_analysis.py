import pandas as pd
import joblib
import shap  # type: ignore[import-unresolved]
import matplotlib.pyplot as plt

# Load model
model = joblib.load("outputs/best_stress_model.pkl")

# Load dataset
data = pd.read_csv("outputs/improved_features.csv")

# Select input features
X = data.drop(columns=["Subject_ID", "Stress_Label"])

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X)

# Display summary graph
shap.summary_plot(
    shap_values,
    X,
    show=False
)

plt.tight_layout()
plt.savefig("outputs/shap_summary.png")
plt.show()

print("SHAP analysis completed!")