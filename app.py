import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Page settings
st.set_page_config(page_title="Heart Disease Prediction", layout="wide")

# Load model
model = pickle.load(open("heart_model.pkl", "rb"))

# Load dataset
data = pd.read_csv("heart_disease_data.csv")

# Sidebar
st.sidebar.title("❤️ Heart Disease App")
menu = st.sidebar.radio("Navigation", ["Home", "Prediction", "Data Analysis", "About"])

# ---------------- HOME ----------------
if menu == "Home":
    st.title("❤️ Heart Disease Prediction System")
    st.write("This ML model predicts whether a person is at risk of heart disease.")

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    st.subheader("Model Details")
    st.success("Algorithm Used: Logistic Regression")
    st.info("Total Features Used: 13")

# ---------------- PREDICTION ----------------
elif menu == "Prediction":
    st.title("🔍 Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 20, 100)
        sex = st.selectbox("Sex", ["Female", "Male"])
        cp = st.slider("Chest Pain Type (0-3)", 0, 3)
        trestbps = st.number_input("Resting Blood Pressure", 80, 200)
        chol = st.number_input("Cholesterol", 100, 400)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
        restecg = st.slider("Rest ECG (0-2)", 0, 2)

    with col2:
        thalach = st.number_input("Max Heart Rate", 60, 220)
        exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
        oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 6.0)
        slope = st.slider("Slope (0-2)", 0, 2)
        ca = st.slider("Number of Major Vessels (0-4)", 0, 4)
        thal = st.slider("Thal (0-3)", 0, 3)

    # Convert categorical values
    sex = 1 if sex == "Male" else 0
    fbs = 1 if fbs == "Yes" else 0
    exang = 1 if exang == "Yes" else 0

    if st.button("Predict"):

        input_data = np.array([[age, sex, cp, trestbps, chol,
                                fbs, restecg, thalach,
                                exang, oldpeak, slope,
                                ca, thal]])

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

# ---------------- DATA ANALYSIS ----------------
elif menu == "Data Analysis":
    st.title("📊 Data Visualization")

    st.subheader("Target Distribution")
    fig1 = plt.figure()
    sns.countplot(x="target", data=data)
    st.pyplot(fig1)

    st.subheader("Correlation Heatmap")
    fig2 = plt.figure(figsize=(10,6))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
    st.pyplot(fig2)

# ---------------- ABOUT ----------------
else:
    st.title("📘 About Project")

    st.write("""
    ### Project Title:
    Heart Disease Prediction Using Machine Learning

   
    ### Technologies Used:
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit

    ### Objective:
    To predict heart disease risk using Logistic Regression and provide a user-friendly dashboard.
    """)
