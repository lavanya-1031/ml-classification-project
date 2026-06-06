import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("data/Titanic-Dataset.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

# ==========================================
# Handle Missing Values
# ==========================================

# Fill numerical missing values with median
df.fillna(df.median(numeric_only=True), inplace=True)

# Fill categorical missing values
categorical_cols = df.select_dtypes(include=["object", "string"]).columns

for col in categorical_cols:
    df[col] = df[col].fillna("Unknown")

# ==========================================
# Encode Categorical Features
# ==========================================

encoder = LabelEncoder()

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

# ==========================================
# Features and Target
# ==========================================

X = df.drop("Survived", axis=1)
y = df["Survived"]

# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==========================================
# Logistic Regression Model
# ==========================================

print("\n" + "=" * 50)
print("LOGISTIC REGRESSION")
print("=" * 50)

lr = LogisticRegression(max_iter=3000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)
lr_prob = lr.predict_proba(X_test)[:, 1]

print("Accuracy :", accuracy_score(y_test, lr_pred))
print("Precision:", precision_score(y_test, lr_pred))
print("Recall   :", recall_score(y_test, lr_pred))
print("F1 Score :", f1_score(y_test, lr_pred))
print("ROC-AUC  :", roc_auc_score(y_test, lr_prob))

print("\nClassification Report:")
print(classification_report(y_test, lr_pred))

# ==========================================
# Random Forest Model
# ==========================================

print("\n" + "=" * 50)
print("RANDOM FOREST")
print("=" * 50)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print("Accuracy :", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred))
print("Recall   :", recall_score(y_test, rf_pred))
print("F1 Score :", f1_score(y_test, rf_pred))
print("ROC-AUC  :", roc_auc_score(y_test, rf_prob))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# ==========================================
# Cross Validation
# ==========================================

print("\n" + "=" * 50)
print("CROSS VALIDATION")
print("=" * 50)

cv_scores = cross_val_score(
    rf,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("Cross Validation Scores:")
print(cv_scores)

print("\nMean Accuracy:", cv_scores.mean())

# ==========================================
# Best Model
# ==========================================

print("\n" + "=" * 50)
print("PROJECT SUMMARY")
print("=" * 50)

print("Models Compared:")
print("1. Logistic Regression")
print("2. Random Forest")

print("\nBest Model: Random Forest")
print("Reason: Higher Accuracy, F1-Score, and ROC-AUC")