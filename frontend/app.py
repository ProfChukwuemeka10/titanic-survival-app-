import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ---- Configuration (works on Streamlit Cloud + locally) ----
API_URL = os.getenv("API_URL") or st.secrets.get("API_URL", None)

if not API_URL:
    st.error(
        "API_URL is not configured. Add it to your `.env` file locally, "
        "or to your Streamlit Cloud secrets."
    )
    st.stop()

PREDICT_URL = f"{API_URL.rstrip('/')}/predict"

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)

st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter passenger information below to predict "
    "whether the passenger would have survived."
)

with st.form("passenger_form"):
    st.subheader("Passenger Information")

    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Gender", ["male", "female"])
    age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
    sibsp = st.number_input("Number of Siblings/Spouses", min_value=0, max_value=10, value=0)
    parch = st.number_input("Number of Parents/Children", min_value=0, max_value=10, value=0)
    fare = st.number_input("Ticket Fare", min_value=0.0, value=30.0)
    cabin = st.text_input("Cabin (optional)")
    embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

    submitted = st.form_submit_button("Predict Survival")

if submitted:
    passenger_data = {
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Cabin": cabin.strip() if cabin.strip() else None,
        "Embarked": embarked,
    }

    try:
        with st.spinner("Getting prediction..."):
            response = requests.post(PREDICT_URL, json=passenger_data, timeout=30)
            response.raise_for_status()
            result = response.json()

        st.subheader("Prediction Result")

        if "prediction" not in result:
            st.error(f"Unexpected API response: {result}")
        elif result["prediction"] == 1:
            st.success("The model predicts that this passenger would have survived.")
        else:
            st.error("The model predicts that this passenger would not have survived.")

    except requests.exceptions.HTTPError as error:
        st.error(
            f"API returned {error.response.status_code}: {error.response.text}"
        )
    except requests.exceptions.ConnectionError:
        st.error(f"Could not reach the API at {PREDICT_URL}. Is the backend running?")
    except requests.exceptions.Timeout:
        st.error("The API request timed out.")
    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")