import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Create models folder
os.makedirs("models", exist_ok=True)

# Load Dataset
df = pd.read_csv("data/Churn_Modelling.csv")

# Drop unnecessary columns
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

# Encode categorical variables
df = pd.get_dummies(
    df,
    columns=["Geography", "Gender"],
    drop_first=True
)

for col in df.columns:
    if df[col].dtype == "bool":
        df[col] = df[col].astype(int)

# Features and Target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Base Learners
base_models = [
    ("knn", KNeighborsClassifier(n_neighbors=5)),
    ("dt", DecisionTreeClassifier(max_depth=6)),
    ("rf", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
]

# Meta Learner
meta_model = LogisticRegression()

# Stacking Classifier
model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model
)

# Train
model.fit(X_train_scaled, y_train)

# Save Model
pickle.dump(
    model,
    open("models/stacking_model.pkl", "wb")
)

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

print("Stacking Classifier trained successfully.")