import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load Model
model = pickle.load(
    open("models/stacking_model.pkl", "rb")
)

scaler = pickle.load(
    open("models/scaler.pkl", "rb")
)

# Load Dataset
df = pd.read_csv("data/Churn_Modelling.csv")

df = df.drop(
    ["RowNumber", "CustomerId", "Surname"],
    axis=1
)

df = pd.get_dummies(
    df,
    columns=["Geography", "Gender"],
    drop_first=True
)

for col in df.columns:
    if df[col].dtype == "bool":
        df[col] = df[col].astype(int)

X = df.drop("Exited", axis=1)
y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test_scaled = scaler.transform(X_test)

pred = model.predict(X_test_scaled)

print("Accuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall   :", recall_score(y_test, pred))
print("F1 Score :", f1_score(y_test, pred))

cm = confusion_matrix(y_test, pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Retained", "Exited"]
)

disp.plot(cmap=plt.cm.Blues)
plt.title("Stacking Classifier Confusion Matrix")
plt.show()