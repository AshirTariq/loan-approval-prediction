
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f3f6fc;
}

[data-testid="stHeader"] {
    background-color: transparent;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #142d4e;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-title {
    color: #17365d;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
}

.result-approved {
    background: #e5f8ed;
    border-left: 7px solid #16a34a;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    color: #166534;
    font-size: 27px;
    font-weight: bold;
}

.result-rejected {
    background: #feecec;
    border-left: 7px solid #dc2626;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    color: #991b1b;
    font-size: 27px;
    font-weight: bold;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #17365d;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #24558a;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #142d4e;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("loan_approval_model.pkl")

model = load_model()


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("# 🏦 LoanPredict")
    st.markdown("---")

    st.markdown("### About the Project")
    st.write(
        "An AI-based application that predicts "
        "loan approval using machine learning."
    )

    st.markdown("---")
    st.markdown("### Model Information")
    st.write("Algorithm: Random Forest")
    st.write("Test Accuracy: 83.74%")

    st.markdown("---")
    st.caption("University AI Lab Project")


# ---------------- MAIN HEADER ----------------
st.markdown(
    '<div class="main-title">Loan Approval Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart financial assessment powered by Machine Learning</div>',
    unsafe_allow_html=True
)

st.info(
    "Enter the applicant's information below to generate "
    "a predicted loan approval result."
)


# ---------------- APPLICATION FORM ----------------
with st.form("loan_form"):

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        married = st.selectbox("Marital Status", ["Yes", "No"])

    with col3:
        dependents = st.selectbox(
            "Number of Dependents", ["0", "1", "2", "3+"]
        )

    col4, col5 = st.columns(2)

    with col4:
        education = st.selectbox(
            "Education", ["Graduate", "Not Graduate"]
        )

    with col5:
        self_employed = st.selectbox(
            "Self Employed", ["Yes", "No"]
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">💰 Financial Information</div>',
        unsafe_allow_html=True
    )

    col6, col7 = st.columns(2)

    with col6:
        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0,
            value=150
        )

    with col7:
        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0,
            value=0
        )

        loan_term = st.selectbox(
            "Loan Amount Term (Months)",
            [360, 180, 120, 240, 60]
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📊 Credit & Property Information</div>',
        unsafe_allow_html=True
    )

    col8, col9 = st.columns(2)

    with col8:
        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda x: (
                "1 - Good Credit History"
                if x == 1.0
                else "0 - No Positive Credit History Recorded"
            )
        )

    with col9:
        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status"
    )


# ---------------- PREDICTION ----------------
if submitted:

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.markdown("---")
        st.markdown("## Prediction Result")

        if prediction == "Y":
            st.markdown(
                '<div class="result-approved">'
                '✓ LOAN APPROVED!'
                '<br><span style="font-size:16px;">'
                'The model predicts that this application '
                'is likely to be approved.</span></div>',
                unsafe_allow_html=True
            )

        else:
            st.markdown(
                '<div class="result-rejected">'
                '✕ LOAN NOT APPROVED'
                '<br><span style="font-size:16px;">'
                'The model predicts that this application '
                'is likely to be rejected.</span></div>',
                unsafe_allow_html=True
            )

        st.caption(
            "This is a machine learning prediction for "
            "educational purposes, not an actual lending decision."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")


# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown(
    "<center style='color:gray;'>"
    "Loan Approval Prediction System | "
    "Powered by Machine Learning & Streamlit"
    "</center>",
    unsafe_allow_html=True
)
