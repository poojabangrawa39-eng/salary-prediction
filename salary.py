import streamlit as st
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Page Configuration
st.set_page_config(
    page_title="Salary Prediction App",
    page_icon="💼",
    layout="centered"
)

# Title
st.title("💼 Salary Prediction App")
st.write("Predict your expected salary based on your experience, domain, and job switches.")

try:
    # Load Dataset
    df = pd.read_csv("salary_dataset.csv")
    df.dropna(inplace=True)

    # Encode Domain
    le_domain = LabelEncoder()
    df["Domain_Encoded"] = le_domain.fit_transform(df["Domain"])

    # Features and Target
    X = df[["YearsExperience", "Domain_Encoded", "JobSwitches"]]
    y = df["Salary"]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Train Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Save & Load Model
    joblib.dump(model, "salary_model.pkl")
    loaded_model = joblib.load("salary_model.pkl")

    # ---------------------------
    # User Input Section
    # ---------------------------

    st.markdown("---")
    st.subheader("📝 Enter Your Details")

    experience = st.number_input(
        "Years of Experience",
        min_value=0.0,
        max_value=30.0,
        value=1.0,
        step=0.5
    )

    domain = st.selectbox(
        "Select Your Domain",
        df["Domain"].unique()
    )

    job_switches = st.number_input(
        "Number of Job Switches",
        min_value=0,
        max_value=10,
        value=0,
        step=1
    )

    # Prediction Button
    if st.button("🚀 Predict Salary"):

        domain_encoded = le_domain.transform([domain])[0]

        input_data = [[
            experience,
            domain_encoded,
            job_switches
        ]]

        prediction = loaded_model.predict(input_data)

        st.balloons()

        st.success(
            f"🎉 Estimated Annual Salary: ₹ {prediction[0]:,.0f}"
        )

except FileNotFoundError:
    st.error("❌ salary_dataset.csv file not found. Keep it in the same folder as salary.py")

except KeyError as e:
    st.error(f"❌ Missing column in CSV: {e}")
    st.write("CSV should contain these columns:")
    st.write([
        "YearsExperience",
        "Domain",
        "JobSwitches",
        "Salary"
    ])