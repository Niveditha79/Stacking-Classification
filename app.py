import streamlit as st
import pandas as pd
import numpy as np
import pickle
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

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
    background: linear-gradient(
        135deg,
        #f8fafc,
        #e0f2fe,
        #f0fdf4
    );
}

*{
    font-family:'Segoe UI',sans-serif;
}

h1,h2,h3,h4,h5,h6{
    color:#1e293b !important;
}

p,label,span,div{
    color:#334155 !important;
}

[data-testid="stSidebar"]{
    background:#dbeafe;
}

div[data-testid="metric-container"]{
    background:white;
    border-radius:15px;
    padding:15px;
    border:1px solid #cbd5e1;
    box-shadow:0px 4px 12px rgba(0,0,0,0.08);
}

.stButton > button{
    background:#2563eb;
    color:white !important;
    border-radius:10px;
    border:none;
    padding:10px 20px;
    font-weight:bold;
}

.stButton > button:hover{
    background:#1d4ed8;
}

.main-title{
    background:linear-gradient(
        90deg,
        #60a5fa,
        #93c5fd
    );
    padding:25px;
    border-radius:20px;
    text-align:center;
    margin-bottom:25px;
    box-shadow:0px 5px 15px rgba(0,0,0,0.1);
}

.main-title h1{
    color:#0f172a !important;
}

.main-title h3{
    color:#1e293b !important;
}

.stDataFrame{
    background:white;
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)
# st.markdown("""
# <style>
# [data-testid="stAppViewContainer"] {
#     background: linear-gradient(135deg, #0f172a, #1e3a8a, #0f172a);
# }

# * {
#     color: white !important;
#     font-family: 'Segoe UI', sans-serif;
# }

# [data-testid="stSidebar"]{
#     background: #0b1329;
# }

# div[data-testid="metric-container"]{
#     background: rgba(255,255,255,0.08);
#     padding: 15px;
#     border-radius: 12px;
# }

# .stButton > button{
#     background: #2563eb;
#     color: white !important;
#     border-radius: 10px;
#     padding: 8px 18px;
#     border: none;
# }

# .stButton > button:hover{
#     background: #1d4ed8;
# }

# .main-title{
#     background: linear-gradient(90deg,#1e40af,#3b82f6);
#     padding:25px;
#     border-radius:18px;
#     text-align:center;
#     margin-bottom:25px;
#     box-shadow:0px 10px 25px rgba(0,0,0,0.4);
# }
# </style>
# """, unsafe_allow_html=True)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.markdown("""
<div class="main-title">
<h1>Customer Churn Prediction</h1>
<h3>Stacking Classifier Banking Retention Dashboard</h3>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:
    model = pickle.load(
        open("models/stacking_model.pkl", "rb")
    )

    scaler = pickle.load(
        open("models/scaler.pkl", "rb")
    )

except:
    st.error(
        "Model files not found. Run model_training.py first."
    )
    st.stop()

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:
    df = pd.read_csv("data/Churn_Modelling.csv")
except:
    st.error(
        "Dataset not found in data/Churn_Modelling.csv"
    )
    st.stop()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "EDA",
        "Model Evaluation",
        "Prediction"
    ]
)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.subheader("Dataset Overview")

    churn_rate = df["Exited"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", df.shape[0])
    c2.metric("Features", df.shape[1]-4)
    c3.metric("Churn Rate", f"{churn_rate:.2f}%")
    c4.metric("Retention Rate", f"{100-churn_rate:.2f}%")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

# --------------------------------------------------
# EDA
# --------------------------------------------------

elif page == "EDA":

    st.subheader("Exploratory Data Analysis")

    tab1, tab2 = st.tabs(
        ["Numerical Features", "Categorical Features"]
    )

    with tab1:

        feature = st.selectbox(
            "Select Feature",
            [
                "CreditScore",
                "Age",
                "Tenure",
                "Balance",
                "EstimatedSalary"
            ]
        )

        fig, ax = plt.subplots()

        ax.hist(
            df[df["Exited"] == 0][feature],
            bins=20,
            alpha=0.6,
            label="Retained"
        )

        ax.hist(
            df[df["Exited"] == 1][feature],
            bins=20,
            alpha=0.6,
            label="Exited"
        )

        ax.set_title(feature)
        ax.legend()

        st.pyplot(fig)

    with tab2:

        feature = st.selectbox(
            "Select Category",
            [
                "Geography",
                "Gender",
                "NumOfProducts",
                "HasCrCard",
                "IsActiveMember"
            ]
        )

        fig, ax = plt.subplots()

        pd.crosstab(
            df[feature],
            df["Exited"]
        ).plot(
            kind="bar",
            stacked=True,
            ax=ax
        )

        st.pyplot(fig)

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":

    eval_df = df.drop(
        ["RowNumber", "CustomerId", "Surname"],
        axis=1
    )

    eval_df = pd.get_dummies(
        eval_df,
        columns=["Geography", "Gender"],
        drop_first=True
    )

    for col in eval_df.columns:
        if eval_df[col].dtype == "bool":
            eval_df[col] = eval_df[col].astype(int)

    X = eval_df.drop("Exited", axis=1)
    y = eval_df["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_test_scaled = scaler.transform(X_test)

    pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{acc:.3f}")
    c2.metric("Precision", f"{prec:.3f}")
    c3.metric("Recall", f"{rec:.3f}")
    c4.metric("F1 Score", f"{f1:.3f}")

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots()

    cm = confusion_matrix(y_test, pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Retained", "Exited"]
    )

    disp.plot(ax=ax)

    st.pyplot(fig)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

elif page == "Prediction":

    st.subheader(
        "Customer Churn Prediction using Stacking Classifier"
    )

    c1, c2 = st.columns(2)

    with c1:

        credit_score = st.slider(
            "Credit Score",
            300,
            850,
            650
        )

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        age = st.slider(
            "Age",
            18,
            100,
            35
        )

        tenure = st.slider(
            "Tenure",
            0,
            10,
            5
        )

    with c2:

        balance = st.number_input(
            "Balance",
            value=60000.0
        )

        num_products = st.slider(
            "Number of Products",
            1,
            4,
            2
        )

        has_card = st.selectbox(
            "Has Credit Card",
            ["No", "Yes"]
        )

        is_active = st.selectbox(
            "Is Active Member",
            ["No", "Yes"]
        )

        salary = st.number_input(
            "Estimated Salary",
            value=100000.0
        )

    if st.button("Predict Using Stacking Classifier"):

        geography_germany = 0
        geography_spain = 0

        if geography == "Germany":
            geography_germany = 1

        elif geography == "Spain":
            geography_spain = 1

        gender_male = 1 if gender == "Male" else 0
        has_card_val = 1 if has_card == "Yes" else 0
        active_val = 1 if is_active == "Yes" else 0

        sample = np.array([[
            credit_score,
            age,
            tenure,
            balance,
            num_products,
            has_card_val,
            active_val,
            salary,
            geography_germany,
            geography_spain,
            gender_male
        ]])

        sample_scaled = scaler.transform(sample)

        prediction = model.predict(sample_scaled)[0]

        probability = model.predict_proba(
            sample_scaled
        )[0][1] * 100

        if prediction == 1:

            st.error(
                f"Customer likely to Exit\n\nChurn Probability: {probability:.2f}%"
            )

        else:

            st.success(
                f"Customer likely to Stay\n\nRetention Probability: {100-probability:.2f}%"
            )