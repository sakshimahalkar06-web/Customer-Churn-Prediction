import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model
model_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "customer_churn_model.pkl"
)

model_package = joblib.load(model_path)

model = model_package["model"]
threshold = model_package["threshold"]

st.title("Customer Churn Prediction")

st.write("Machine Learning Model Connected Successfully!")

st.success("Your trained model is loaded and ready!")


st.title("Customer Churn Prediction")
st.write("Enter customer details to predict churn.")

# Customer information
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.number_input("Tenure (Months)", 0, 72, 12)
    PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines = st.selectbox(
        "Multiple Lines", ["No", "Yes", "No phone service"]
    )
    InternetService = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    OnlineSecurity = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    OnlineBackup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )

with col2:
    DeviceProtection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )
    TechSupport = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    StreamingTV = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    StreamingMovies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )
    Contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    PaperlessBilling = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )
    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    MonthlyCharges = st.number_input(
        "Monthly Charges", min_value=0.0, value=70.0
    )
    TotalCharges = st.number_input(
        "Total Charges", min_value=0.0, value=840.0
    )

st.write("Customer details entered successfully!")

# Prepare customer data
if st.button("Predict Customer Churn"):

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

    churn_probability = model.predict_proba(customer_data)[0][1]

    if churn_probability >= threshold:
        st.error("Prediction: Customer is likely to CHURN!")
    else:
        st.success("Prediction: Customer is likely to STAY!")

    st.write(
        "Churn Probability:",
        round(churn_probability * 100, 2),
        "%"
    )

    