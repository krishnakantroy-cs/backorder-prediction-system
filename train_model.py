# ================================
# BACKORDER PREDICTION MODEL
# ================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ================================
# 1. LOAD DATA (LIMIT ROWS FOR SPEED)
# ================================
print("Loading dataset...")

df = pd.read_csv("data/train.csv", nrows=10000)  # limit data

print("Dataset Shape:", df.shape)
print(df.head())


# ================================
# 2. DATA CLEANING
# ================================
print("\nCleaning data...")

# Fill missing values
df.fillna(0, inplace=True)

# Convert Yes/No to 1/0
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].replace({'Yes': 1, 'No': 0})

# Drop unnecessary column
if 'sku' in df.columns:
    df.drop('sku', axis=1, inplace=True)


# ================================
# 3. FEATURES & TARGET
# ================================
print("\nPreparing features...")

X = df.drop("went_on_backorder", axis=1)
y = df["went_on_backorder"]


# ================================
# 4. TRAIN-TEST SPLIT
# ================================
print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ================================
# 5. TRAIN MODEL
# ================================
print("\nTraining model...")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# ================================
# 6. EVALUATE MODEL
# ================================
print("\nEvaluating model...")

y_pred = model.predict(X_test)

print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# ================================
# 7. SAVE MODEL
# ================================
print("\nSaving model...")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as model.pkl")


# ================================
# DONE
# ================================
print("\n🔥 Day 1 Completed Successfully!")