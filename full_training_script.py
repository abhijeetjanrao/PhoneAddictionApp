# -*- coding: utf-8 -*-
"""
full_training_script.py
Phone Addiction Prediction - Training Script
"""

# --------------------------
# Import Libraries
# --------------------------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
import pickle

# --------------------------
# Load Dataset
# --------------------------
data_path = r"C:\Users\Asus\OneDrive\Desktop\PhoneAddictionApp\teen_phone_addiction_dataset (1).csv"
df = pd.read_csv(data_path)

# Strip whitespace from column names
df.columns = df.columns.str.strip()

# Drop unnecessary columns
columns_to_drop = ["ID", "Name", "Location", "School_Grade"]
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

# Create binary target: 1 = Addicted (Addiction_Level >= 5), 0 = Not Addicted
df["Addicted"] = (df["Addiction_Level"] >= 5).astype(int)

# Separate features and target
X = df.drop(columns=["Addiction_Level", "Addicted"])
y = df["Addicted"]

# One-hot encode categorical variables
X = pd.get_dummies(X, drop_first=True)

# Standardize numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Save scaler for later use
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
    print("✅ scaler.pkl saved successfully!")

# --------------------------
# Train-Test Split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# --------------------------
# Define Models and Hyperparameters
# --------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    "SVM": SVC(probability=True, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=42)
}

param_grids = {
    "Decision Tree": {
        "criterion": ["gini", "entropy"],
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 5]
    },
    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"]  # liblinear supports l1+l2
    },
    "SVM": {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf", "poly"],
        "gamma": ["scale", "auto"]
    },
    "Random Forest": {
        "n_estimators": [50, 100, 200],
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }
}

# --------------------------
# Train, Tune, and Evaluate
# --------------------------
results = []

for name, model in models.items():
    print(f"\n--- Tuning {name} ---")
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    # Save model
    with open(f"{name.replace(' ', '_').lower()}_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
        print(f"✅ {name.replace(' ', '_').lower()}_model.pkl saved successfully!")

    # Predictions
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:,1] if hasattr(best_model, "predict_proba") else None

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    print(classification_report(y_test, y_pred, zero_division=0))

    results.append({
        "Model": name,
        "Best Params": grid_search.best_params_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

# --------------------------
# Summary Results
# --------------------------
results_df = pd.DataFrame(results)
print("\n=== FINAL RESULTS ===")
print(results_df)

# Save results to CSV
results_df.to_csv("model_results.csv", index=False)
print("✅ model_results.csv saved successfully!")
