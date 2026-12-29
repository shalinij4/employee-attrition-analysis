
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "dataset" / "HR-Employee-Attrition.csv"

# Load saved files
model = joblib.load(BASE_DIR / "attrition_model.pkl")
feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")
df = pd.read_csv(DATA_PATH)

# Remove unnecessary columns
df = df.drop(
    columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
)

# Remove target column
employee_data = df.drop(columns=["Attrition"])

# Page heading
st.title("📊 Employee Attrition Prediction")
st.write("Predict whether an employee is likely to leave the organization.")
st.divider()

st.subheader("Enter Employee Details")

user_input = {}

# Employee input form
with st.form("employee_form"):

    cols = st.columns(5)

    for i, column in enumerate(employee_data.columns):

        with cols[i % 5]:

            if employee_data[column].dtype == "object":

                options = sorted(
                    employee_data[column].dropna().unique().tolist()
                )

                user_input[column] = st.selectbox(
                    column,
                    options
                )

            else:

                minimum = int(employee_data[column].min())
                maximum = int(employee_data[column].max())
                default = int(employee_data[column].median())

                user_input[column] = st.number_input(
                    column,
                    min_value=minimum,
                    max_value=maximum,
                    value=default
                )

    submitted = st.form_submit_button(
        "Predict Attrition",
        use_container_width=True
    )

# Prediction
if submitted:

    input_df = pd.DataFrame([user_input])

    # Preserve the same categorical encoding used during training
    for column in input_df.select_dtypes(include="object").columns:
        categories = sorted(
            employee_data[column].dropna().unique().tolist()
        )
        input_df[column] = pd.Categorical(
            input_df[column],
            categories=categories
        )

    input_encoded = pd.get_dummies(
        input_df,
        drop_first=True
    )

    # Match training features
    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Make prediction
    prediction = model.predict(input_encoded)[0]
    probabilities = model.predict_proba(input_encoded)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Prediction: Employee may leave")
    else:
        st.success("✅ Prediction: Employee is likely to stay")

    st.metric(
        "Estimated probability of leaving",
        f"{probabilities[1] * 100:.2f}%"
    )

    st.caption(
        "This is a machine-learning estimate, not a certainty "
        "or a substitute for HR judgment."
    )
