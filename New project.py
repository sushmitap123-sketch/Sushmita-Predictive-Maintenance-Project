# ==========================================
# PREDICTIVE MAINTENANCE AI SYSTEM
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\nPREDICTIVE MAINTENANCE AI SYSTEM")

# 1. LOAD DATASET

data = pd.read_csv(
    r"C:\Users\Asus\Desktop\PredictiveMaintenanceAI\ai4i2020.csv"
)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", data.shape)

# 2. DATA ANALYSIS

print("\nDataset Information:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nMachine Failure Count:")
print(data["Machine failure"].value_counts())

# 3. DATA VISUALIZATION

plt.figure(figsize=(7, 5))
sns.countplot(x="Machine failure", data=data)
plt.title("Machine Failure Analysis")
plt.show()

plt.figure(figsize=(7, 5))
sns.histplot(data["Air temperature [K]"], kde=True)
plt.title("Air Temperature Distribution")
plt.show()

plt.figure(figsize=(7, 5))
sns.boxplot(
    x="Machine failure",
    y="Torque [Nm]",
    data=data
)
plt.title("Torque vs Machine Failure")
plt.show()

print("\nVisualization Completed!")

# 4. DATA PREPROCESSING

data = data.drop(["UDI", "Product ID"], axis=1)

data = pd.get_dummies(
    data,
    columns=["Type"],
    drop_first=True
)

X = data.drop("Machine failure", axis=1)
y = data["Machine failure"]

print("\nData Preprocessing Completed!")
print("Features:", X.columns.tolist())

# 5. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. RANDOM FOREST MODEL

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 7. MODEL EVALUATION

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Confusion Matrix Graph

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 8. FEATURE IMPORTANCE

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(9, 5))
importance.plot(kind="bar")
plt.title("Machine Failure Feature Importance")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

# 9. MACHINE FAILURE PREDICTION

sample = X_test.iloc[[0]]

prediction = model.predict(sample)[0]

probability = model.predict_proba(sample)[0][1]

print("\nMachine Prediction Result:")

if prediction == 1:
    print("Warning: Machine Failure Predicted!")
else:
    print("Machine Condition: Normal")

print("Failure Probability:", round(probability * 100, 2), "%")

# 10. SAVE MODEL

joblib.dump(
    model,
    "predictive_maintenance_model.pkl"
)

print("\nModel Saved Successfully!")

print("\nPROJECT EXECUTION COMPLETED!")
