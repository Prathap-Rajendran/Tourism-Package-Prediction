
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. Project and model configuration
# --------------------------------------------------

PROJECT_PATH = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_PATH
    / "tourism_project"
    / "deployment"
    / "tourism_xgb_model.pkl"
)

# --------------------------------------------------
# 2. Load trained model
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# --------------------------------------------------
# 3. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Tourism Package Prediction",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Tourism Package Prediction")
st.write(
    "Predict whether a customer is likely to purchase "
    "a tourism package based on customer information."
)

st.divider()

# --------------------------------------------------
# 4. Customer input form
# --------------------------------------------------

st.subheader("Customer Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Personal Details")

        Age = st.number_input(
            "Age", min_value=18, max_value=100, value=35
        )

        Gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        MaritalStatus = st.selectbox(
            "Marital Status",
            ["Single", "Married", "Divorced"]
        )

        
        Occupation = st.selectbox(
            "Occupation",
            ["Free Lancer", "Large Business", "Salaried", "Small Business"]
        )

        MonthlyIncome = st.number_input(
            "Monthly Income", min_value=0, value=30000
        )

        TypeofContact = st.selectbox(
            "Type of Contact",
            ["Self Enquiry", "Company Invited"]
        )

    with col2:
        st.markdown("### Travel Preferences")

        CityTier = st.selectbox(
            "City Tier", [1, 2, 3]
        )

        NumberOfPersonVisiting = st.number_input(
            "Number of Persons Visiting",
            min_value=1, max_value=10, value=2
        )

        PreferredPropertyStar = st.selectbox(
            "Preferred Property Star", [3, 4, 5]
        )

        NumberOfTrips = st.number_input(
            "Number of Trips per Year",
            min_value=0, max_value=50, value=2
        )

        Passport = st.selectbox(
            "Has Passport?", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        OwnCar = st.selectbox(
            "Owns a Car?", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        NumberOfChildrenVisiting = st.number_input(
            "Number of Children Visiting",
            min_value=0, max_value=10, value=0
        )

        Designation = st.selectbox(
            "Designation",
            ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
        )

    submit_button = st.form_submit_button(
        "Predict Tourism Package Purchase",
        use_container_width=True
    )

# --------------------------------------------------
# 5. Prediction
# --------------------------------------------------

if submit_button:

    input_data = pd.DataFrame([{
        "Age": Age,
        "TypeofContact": TypeofContact,
        "CityTier": CityTier,
        "Occupation": Occupation,
        "Gender": Gender,
        "NumberOfPersonVisiting": NumberOfPersonVisiting,
        "PreferredPropertyStar": PreferredPropertyStar,
        "MaritalStatus": MaritalStatus,
        "NumberOfTrips": NumberOfTrips,
        "Passport": Passport,
        "OwnCar": OwnCar,
        "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
        "Designation": Designation,
        "MonthlyIncome": MonthlyIncome
    }])

    try:
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        purchase_probability = probabilities[1] * 100

        st.divider()
        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            if prediction == 1:
                st.success(
                    "Customer is predicted as likely to purchase."
                )
            else:
                st.warning(
                    "Customer is predicted as unlikely to purchase."
                )

        with result_col2:
            st.metric(
                "Purchase Probability",
                f"{purchase_probability:.2f}%"
            )

        st.progress(float(probabilities[1]))

        st.caption(
            "This is a model estimate, not a guarantee of customer behaviour."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
