
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Accident Severity Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.stApp {
    background-color: #f5f7fb;
}

h1 {
    color: #16345c;
}

h2, h3 {
    color: #23466d;
}

div.stButton > button {
    background-color: #164b85;
    color: white;
    border-radius: 8px;
    height: 48px;
    width: 100%;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #0d3159;
    color: white;
}

.result-box {
    padding: 22px;
    border-radius: 12px;
    background-color: #e8f1fb;
    text-align: center;
    border: 1px solid #b9d3ed;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("accident_model.pkl")


try:
    bundle = load_model()

    model = bundle["model"]
    label_encoders = bundle["label_encoders"]
    target_encoder = bundle["target_encoder"]

    imputer_num = bundle["imputer_num"]
    imputer_cat = bundle["imputer_cat"]

    num_cols = bundle["num_cols"]
    cat_cols = bundle["cat_cols"]

    feature_columns = bundle["feature_columns"]

    st.sidebar.success("ML Model Loaded Successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.exception(e)
    st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🚗 Accident AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Severity Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Machine Learning Based Road Accident "
    "Severity Prediction System"
)


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.title("🚗 Road Accident Severity Prediction")

    st.markdown(
        "### Intelligent Accident Analysis Using Machine Learning"
    )

    st.markdown("---")

    st.write("""
    Welcome to the Road Accident Severity Prediction System.

    This application uses a trained Machine Learning model
    to predict the severity of road accidents based on
    accident-related information.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("🚘 Accident Details")

    with col2:
        st.success("🤖 ML Prediction")

    with col3:
        st.warning("📊 Severity Analysis")

    st.markdown("---")

    st.subheader("How does the system work?")

    st.write("""
    1. Enter the accident-related details.
    2. The system processes the input data.
    3. The trained ML model predicts accident severity.
    4. The prediction result and confidence are displayed.
    """)

    st.caption(
        "This tool provides model predictions for informational "
        "and research purposes, not real-world emergency decisions."
    )


# ==========================================
# SEVERITY PREDICTION PAGE
# ==========================================

elif page == "Severity Prediction":

    st.title("🚗 Accident Severity Prediction")

    st.markdown(
        "### Enter Accident Details to Predict Severity"
    )

    st.markdown("---")

    input_data = {}

    # ======================================
    # INPUT FORM
    # ======================================

    with st.form("accident_prediction_form"):

        st.subheader("Accident Information")

        col1, col2 = st.columns(2)

        for i, col in enumerate(feature_columns):

            container = col1 if i % 2 == 0 else col2

            with container:

                if col in num_cols:

                    input_data[col] = st.number_input(
                        f"{col}",
                        value=0.0,
                        key=f"input_{col}"
                    )

                elif col in cat_cols:

                    encoder = label_encoders[col]

                    categories = list(encoder.classes_)

                    input_data[col] = st.selectbox(
                        f"{col}",
                        options=categories,
                        key=f"input_{col}"
                    )

                else:

                    input_data[col] = st.text_input(
                        f"{col}",
                        key=f"input_{col}"
                    )

        submitted = st.form_submit_button(
            "🔍 Predict Accident Severity"
        )

    # ======================================
    # MAKE PREDICTION
    # ======================================

    if submitted:

        try:

            # Create input dataframe
            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            # Numerical preprocessing
            X_num = input_df[num_cols].copy()

            if num_cols:

                X_num = pd.DataFrame(
                    imputer_num.transform(X_num),
                    columns=num_cols
                )

            # Categorical preprocessing
            X_cat = input_df[cat_cols].copy()

            if cat_cols:

                X_cat = pd.DataFrame(
                    imputer_cat.transform(X_cat),
                    columns=cat_cols
                )

                for col in cat_cols:

                    X_cat[col] = label_encoders[col].transform(
                        X_cat[col].astype(str)
                    )

            # Combine numerical and categorical features
            final_input = pd.concat(
                [X_num, X_cat],
                axis=1
            )

            # Maintain original feature order
            final_input = final_input[feature_columns]

            # Make prediction
            prediction = model.predict(final_input)

            # Decode prediction
            predicted_label = target_encoder.inverse_transform(
                prediction.astype(int)
            )[0]

            # ==================================
            # DISPLAY RESULT
            # ==================================

            st.markdown("---")

            st.subheader("🎯 Prediction Result")

            st.markdown(
                f"""
                <div class="result-box">
                    <h3>Predicted Accident Severity</h3>
                    <h1>{predicted_label}</h1>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success("Prediction completed successfully!")

            # ==================================
            # PREDICTION CONFIDENCE
            # ==================================

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    final_input
                )[0]

                st.subheader("📊 Prediction Confidence")

                probability_data = []

                for class_id, probability in zip(
                    model.classes_,
                    probabilities
                ):

                    label = target_encoder.inverse_transform(
                        [int(class_id)]
                    )[0]

                    probability_data.append({
                        "Severity": str(label),
                        "Confidence (%)": round(
                            probability * 100, 2
                        )
                    })

                probability_df = pd.DataFrame(
                    probability_data
                )

                st.bar_chart(
                    probability_df.set_index("Severity")
                )

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Prediction confidence is a model-estimated "
                "probability, not a guarantee."
            )

        except Exception as e:

            st.error(f"Prediction Error: {str(e)}")

            st.exception(e)


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.markdown("---")

    st.subheader("Road Accident Severity Prediction")

    st.write("""
    This project uses Machine Learning techniques to predict
    road accident severity based on accident-related features.

    The model was trained using a dataset and saved along
    with its preprocessing components.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Imbalanced-learn
    - Joblib
    - Balanced Random Forest Classifier
    """)

    st.subheader("Model Information")

    st.write(
        f"Number of input features: {len(feature_columns)}"
    )

    st.write(
        f"Numerical features: {len(num_cols)}"
    )

    st.write(
        f"Categorical features: {len(cat_cols)}"
    )

    st.write(
        "Target variable: Accident_severity"
    )

    st.write(
        "Algorithm: Balanced Random Forest Classifier"
    )

    st.markdown("---")

    st.caption(
        "Road Accident Severity Prediction System | ML Project"
    )
