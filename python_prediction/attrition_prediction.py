import pandas as pd

# Load the employee dataset
from pathlib import Path
import pandas as pd

csv_path = Path(__file__).resolve().parent.parent / "dataset" / "HR-Employee-Attrition.csv"
df = pd.read_csv(csv_path)
#df = pd.read_csv("HR-Employee-Attrition.csv")

# Display first five rows
print(df.head())

# Display dataset shape
print("\nDataset Shape:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Check attrition distribution
print("\nAttrition Distribution:")
print(df["Attrition"].value_counts())


import pandas as pd
from pathlib import Path

# Load dataset
csv_path = Path(__file__).resolve().parent.parent / "dataset" / "HR-Employee-Attrition.csv"
df = pd.read_csv(csv_path)

# Remove unnecessary columns
df = df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"])

# Convert target into numbers
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

# Separate features and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True)

print("Data preparation completed!")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)
print("\nTarget distribution:")
print(y.value_counts())

#

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create machine learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

#

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("-----------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Stayed", "Left"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


#

import matplotlib.pyplot as plt
import seaborn as sns

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Left"],
    yticklabels=["Stayed", "Left"]
)

plt.title("Employee Attrition - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()


#

import joblib

# Save trained model
joblib.dump(model, "attrition_model.pkl")

# Save the feature columns used during training
joblib.dump(list(X.columns), "feature_columns.pkl")

print("\nModel saved successfully!")
print("Feature columns saved successfully!")