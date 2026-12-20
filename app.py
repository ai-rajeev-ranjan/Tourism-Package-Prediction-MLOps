
"""
Tourism Package Prediction - Streamlit Application

Predicts whether a customer is likely to purchase
the Wellness Tourism Package using a trained Random Forest model.
"""

from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# 1. Project Configuration
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.joblib"
THRESHOLD_PATH = PROJECT_DIR / "models" / "threshold.json"

# ---------------------------------------------------------
# 2. Load Model and Classification Threshold
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    """Load the trained model and classification threshold."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLD_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        threshold = json.load(file)["classification_threshold"]

    return model, threshold


# ---------------------------------------------------------
# 3. Streamlit Page Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Tourism Package Prediction",
    page_icon="🏖️",
    layout="wide"
)

st.title("🏖️ Wellness Tourism Package Prediction")

st.write(
    "Enter customer information to predict whether the customer "
    "is likely to purchase the Wellness Tourism Package."
)

# ---------------------------------------------------------
# 4. Customer Input Form
# ---------------------------------------------------------

with st.form("customer_prediction_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age", min_value=18, max_value=61, value=35
        )
        city_tier = st.selectbox("City Tier", [1, 2, 3])
        duration_of_pitch = st.number_input(
            "Duration of Pitch (minutes)",
            min_value=5.0, max_value=127.0, value=15.0
        )
        number_of_person_visiting = st.number_input(
            "Number of Persons Visiting",
            min_value=1, max_value=5, value=2
        )

        number_of_followups = st.number_input(
            "Number of Follow-ups",
            min_value=1, max_value=6, value=3
        )
        preferred_property_star = st.selectbox(
            "Preferred Property Star", [3, 4, 5]
        )

    with col2:
        number_of_trips = st.number_input(
            "Number of Trips",
            min_value=1, max_value=22, value=3
        )
        passport = st.selectbox("Passport", [0, 1])
        pitch_satisfaction_score = st.selectbox(
            "Pitch Satisfaction Score", [1, 2, 3, 4, 5]
        )
        own_car = st.selectbox("Own Car", [0, 1])
        number_of_children_visiting = st.number_input(
            "Number of Children Visiting",
            min_value=0, max_value=3, value=0
        )
        monthly_income = st.number_input(
            "Monthly Income (INR)",
            min_value=1000.0, max_value=98678.0, value=25000.0
        )

    with col3:
        type_of_contact = st.selectbox(
            "Type of Contact",
            ["Company Invited", "Self Enquiry"]
        )
        occupation = st.selectbox(
            "Occupation",
            ["Free Lancer", "Large Business", "Salaried", "Small Business"]
        )
        gender = st.selectbox("Gender", ["Fe Male", "Female", "Male"])
        product_pitched = st.selectbox(
            "Product Pitched",
            ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"]
        )
        marital_status = st.selectbox(
            "Marital Status",
            ["Single", "Married", "Divorced", "Unmarried"]
        )
        designation = st.selectbox(
            "Designation",
            ["Executive", "Manager", "Senior Manager",
             "AVP", "VP"]
        )

    submitted = st.form_submit_button(
        "Predict Purchase", use_container_width=True
    )

# ---------------------------------------------------------
# 5. Generate Prediction
# ---------------------------------------------------------

if submitted:

    try:
        model, threshold = load_model()

        # Keep feature names and order consistent with training.
        customer_data = pd.DataFrame([{
            "Age": age,
            "CityTier": city_tier,
            "DurationOfPitch": duration_of_pitch,
            "NumberOfPersonVisiting": number_of_person_visiting,
            "NumberOfFollowups": number_of_followups,
            "PreferredPropertyStar": preferred_property_star,
            "NumberOfTrips": number_of_trips,
            "Passport": passport,
            "PitchSatisfactionScore": pitch_satisfaction_score,
            "OwnCar": own_car,
            "NumberOfChildrenVisiting": number_of_children_visiting,
            "MonthlyIncome": monthly_income,
            "TypeofContact": type_of_contact,
            "Occupation": occupation,
            "Gender": gender,
            "ProductPitched": product_pitched,
            "MaritalStatus": marital_status,
            "Designation": designation
        }])

        probability = model.predict_proba(customer_data)[0, 1]
        prediction = int(probability >= threshold)

        st.subheader("Prediction Result")

        st.metric(
            "Purchase Probability",
            f"{probability:.2%}"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.success(
                "Likely to Purchase the Wellness Tourism Package."
            )
        else:
            st.info(
                "Unlikely to Purchase the Wellness Tourism Package."
            )

        st.caption(
            f"Classification threshold used: {threshold:.2f}"
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
