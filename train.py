import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -------------------------------
# Load Dataset
# -------------------------------
print("Loading Dataset...")

df = pd.read_csv("dataset/Cancer.csv")

print(df.head())

# -------------------------------
# Data Cleaning
# -------------------------------

if "id" in df.columns:
    df.drop("id", axis=1, inplace=True)

if "Unnamed: 32" in df.columns:
    df.drop("Unnamed: 32", axis=1, inplace=True)

# Convert Diagnosis into Numeric
encoder = LabelEncoder()
df["diagnosis"] = encoder.fit_transform(df["diagnosis"])

# -------------------------------
# Features & Target
# -------------------------------

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------------
# Feature Scaling
# -------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# Logistic Regression
# -------------------------------

print("\nTraining Logistic Regression...")

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_prediction = lr.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_prediction)

print("\n===== Logistic Regression =====")
print("Accuracy :", lr_accuracy)
print(classification_report(y_test, lr_prediction))
print(confusion_matrix(y_test, lr_prediction))

# -------------------------------
# Random Forest
# -------------------------------

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

rf_prediction = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_prediction)

print("\n===== Random Forest =====")
print("Accuracy :", rf_accuracy)
print(classification_report(y_test, rf_prediction))
print(confusion_matrix(y_test, rf_prediction))

# -------------------------------
# Save Best Model
# -------------------------------

os.makedirs("models", exist_ok=True)

if rf_accuracy >= lr_accuracy:
    best_model = rf
    model_name = "Random Forest"
else:
    best_model = lr
    model_name = "Logistic Regression"

joblib.dump(best_model, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(list(X.columns), "models/features.pkl")

print("\n===================================")
print("Best Model :", model_name)
print("Model Saved Successfully!")
print("===================================")