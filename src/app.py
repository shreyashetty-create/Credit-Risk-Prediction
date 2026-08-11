import os
import sys

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

SRC_DIR = os.path.join(
    BASE_DIR,
    "src"
)

if SRC_DIR not in sys.path:

    sys.path.insert(
        0,
        SRC_DIR
    )


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide",
)


# ============================================================
# PROJECT PATHS
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "credit_risk_model.pkl"
)



# ============================================================
# LOAD PRODUCTION MODEL
# ============================================================

@st.cache_resource
def load_model():
    """
    Load the trained production model once.

    @st.cache_resource ensures that Streamlit does not reload
    the model every time the user changes an input or interacts
    with the application.
    """

    if not os.path.exists(MODEL_PATH):

        st.error(
            f"Production model not found:\n{MODEL_PATH}"
        )

        st.stop()

    model = joblib.load(MODEL_PATH)

    return model


model = load_model()

# ============================================================
# LOAD SHAP EXPLAINER
# ============================================================

@st.cache_resource
def load_shap_resources():
    """
    Create and cache the SHAP explainer resources.

    The production model is loaded only once and the expensive
    SHAP explainer creation is also cached across Streamlit
    reruns.
    """

    import shap

    # --------------------------------------------------------
    # Identify the actual model
    # --------------------------------------------------------

    if hasattr(model, "named_steps"):

        actual_model = model.named_steps.get("model")

    else:

        actual_model = model


    # --------------------------------------------------------
    # Identify model type
    # --------------------------------------------------------

    model_name = (
        actual_model.__class__.__name__
    )


    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    if model_name == "RandomForestClassifier":

        # ----------------------------------------------------
        # Extract preprocessing pipeline
        # ----------------------------------------------------

        if hasattr(model, "named_steps"):

            preprocessing_steps = []

            for name, step in model.named_steps.items():

                if name != "model":

                    preprocessing_steps.append(step)

        else:

            preprocessing_steps = []


        # ----------------------------------------------------
        # Create SHAP TreeExplainer
        # ----------------------------------------------------

        explainer = shap.TreeExplainer(
            actual_model
        )

        return {
            "explainer": explainer,
            "model_type": "tree",
            "actual_model": actual_model,
            "preprocessing_steps": preprocessing_steps,
        }


    # --------------------------------------------------------
    # Gradient Boosting
    # --------------------------------------------------------

    elif model_name == "GradientBoostingClassifier":

        if hasattr(model, "named_steps"):

            preprocessing_steps = []

            for name, step in model.named_steps.items():

                if name != "model":

                    preprocessing_steps.append(step)

        else:

            preprocessing_steps = []


        explainer = shap.TreeExplainer(
            actual_model
        )

        return {
            "explainer": explainer,
            "model_type": "tree",
            "actual_model": actual_model,
            "preprocessing_steps": preprocessing_steps,
        }


    # --------------------------------------------------------
    # Logistic Regression
    # --------------------------------------------------------

    elif model_name == "LogisticRegression":

        if hasattr(model, "named_steps"):

            preprocessing_steps = []

            for name, step in model.named_steps.items():

                if name != "model":

                    preprocessing_steps.append(step)

        else:

            preprocessing_steps = []


        return {
            "explainer": None,
            "model_type": "linear",
            "actual_model": actual_model,
            "preprocessing_steps": preprocessing_steps,
        }


    # --------------------------------------------------------
    # Unsupported model
    # --------------------------------------------------------

    else:

        return {
            "explainer": None,
            "model_type": "unsupported",
            "actual_model": actual_model,
            "preprocessing_steps": [],
        }


shap_resources = load_shap_resources()
# ============================================================
# FEATURE ORDER
# ============================================================

FEATURE_ORDER = [

    "laufkont",
    "laufzeit",
    "moral",
    "verw",
    "hoehe",
    "sparkont",
    "beszeit",
    "rate",
    "famges",
    "buerge",
    "wohnzeit",
    "verm",
    "alter",
    "weitkred",
    "wohn",
    "bishkred",
    "beruf",
    "pers",
    "telef",
    "gastarb",

]


# ============================================================
# HUMAN-READABLE MAPPINGS
# ============================================================

LAUFKONT_OPTIONS = {

    "No checking account": 1,
    "Checking account < 0 DM": 2,
    "Checking account 0–200 DM": 3,
    "Checking account > 200 DM": 4,

}

MORAL_OPTIONS = {

    "No credits taken / all credits paid back": 0,
    "All credits at this bank paid back": 1,
    "Existing credits paid back duly": 2,
    "Delay in paying previous credits": 3,
    "Critical / other existing credits": 4,
    "Very critical account": 5,

}

VERW_OPTIONS = {

    "No known savings / investment": 0,
    "Car or other vehicle": 1,
    "Real estate": 2,
    "Savings agreement / life insurance": 3,
    "Other property": 4,

}

SPARKONT_OPTIONS = {

    "Unknown / no savings": 1,
    "Below 100 DM": 2,
    "100–500 DM": 3,
    "500–1000 DM": 4,
    "Above 1000 DM": 5,

}

BESZEIT_OPTIONS = {

    "Unemployed": 1,
    "Less than 1 year": 2,
    "1–4 years": 3,
    "4–7 years": 4,
    "More than 7 years": 5,

}

RATE_OPTIONS = {

    "Below 20%": 1,
    "20–25%": 2,
    "25–35%": 3,
    "Above 35%": 4,

}

FAMGES_OPTIONS = {

    "Male: divorced/separated": 1,
    "Female: divorced/separated/married": 2,
    "Male: single": 3,
    "Male: married/widowed": 4,

}

BUERGE_OPTIONS = {

    "None": 1,
    "Co-applicant": 2,
    "Guarantor": 3,

}

WOHNZEIT_OPTIONS = {

    "Less than 1 year": 1,
    "1–4 years": 2,
    "4–7 years": 3,
    "More than 7 years": 4,

}

VERM_OPTIONS = {

    "Real estate": 1,
    "Building society savings / life insurance": 2,
    "Car or other": 3,
    "Unknown / no property": 4,

}

WEITKRED_OPTIONS = {

    "None": 1,
    "Bank": 2,
    "Stores": 3,

}

WOHN_OPTIONS = {

    "Rent": 1,
    "Own": 2,
    "For free": 3,

}

BISHKRED_OPTIONS = {

    "No credits": 1,
    "1 credit": 2,
    "2–3 credits": 3,
    "4+ credits": 4,

}

BERUF_OPTIONS = {

    "Unskilled / non-resident": 1,
    "Unskilled / resident": 2,
    "Skilled employee / official": 3,
    "Management / self-employed / highly qualified": 4,

}

PERS_OPTIONS = {

    "Male": 1,
    "Female": 2,

}

TELEF_OPTIONS = {

    "No": 1,
    "Yes": 2,

}

GASTARB_OPTIONS = {

    "No": 1,
    "Yes": 2,

}


# ============================================================
# HELPER
# ============================================================

def get_numeric_value(
    options,
    selected_label
):

    return options[
        selected_label
    ]


# ============================================================
# HEADER
# ============================================================

st.title(
    "💳 Credit Risk Prediction"
)

st.markdown(
    """
    ### Assess an applicant's credit risk

    Enter the applicant's financial and personal
    information below. The trained production model
    will estimate the probability of the applicant
    belonging to the positive credit class.
    """
)

st.info(
    """
    **How to use this application**

    Select the option that best describes the applicant.
    The technical numerical codes used internally by the
    machine learning model are handled automatically.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "📋 Applicant Information"
)

st.sidebar.markdown(
    """
    Enter the applicant's information
    using the fields below.
    """
)


# ============================================================
# APPLICATION FORM
# ============================================================

with st.form(
    "credit_risk_form"
):

    # ========================================================
    # CREDIT ACCOUNT
    # ========================================================

    st.subheader(
        "🏦 Credit Account Information"
    )

    col1, col2 = st.columns(2)

    with col1:

        laufkont_label = st.selectbox(
            "Checking Account Status",
            list(
                LAUFKONT_OPTIONS.keys()
            ),
            help=(
                "Describes the applicant's "
                "current checking account status."
            ),
        )

        laufzeit = st.slider(
            "Credit Duration (months)",
            min_value=4,
            max_value=72,
            value=18,
            step=1,
            help=(
                "Duration of the requested "
                "credit in months."
            ),
        )

        moral_label = st.selectbox(
            "Credit History",
            list(
                MORAL_OPTIONS.keys()
            ),
            help=(
                "Represents the applicant's "
                "previous credit repayment history."
            ),
        )

        verw_label = st.selectbox(
            "Purpose / Asset Type",
            list(
                VERW_OPTIONS.keys()
            ),
            help=(
                "Main purpose or asset associated "
                "with the credit."
            ),
        )

    with col2:

        hoehe = st.number_input(
            "Credit Amount (DM)",
            min_value=250,
            max_value=20000,
            value=2500,
            step=50,
            help=(
                "Amount of credit requested."
            ),
        )

        sparkont_label = st.selectbox(
            "Savings Account Status",
            list(
                SPARKONT_OPTIONS.keys()
            ),
            help=(
                "Approximate amount of savings "
                "available to the applicant."
            ),
        )

        beszeit_label = st.selectbox(
            "Employment Duration",
            list(
                BESZEIT_OPTIONS.keys()
            ),
            help=(
                "How long the applicant has "
                "been employed."
            ),
        )

        rate_label = st.selectbox(
            "Installment Rate",
            list(
                RATE_OPTIONS.keys()
            ),
            help=(
                "Percentage of disposable income "
                "used for credit installments."
            ),
        )


    # ========================================================
    # PERSONAL INFORMATION
    # ========================================================

    st.divider()

    st.subheader(
        "👤 Personal Information"
    )

    col1, col2 = st.columns(2)

    with col1:

        famges_label = st.selectbox(
            "Family / Marital Status",
            list(
                FAMGES_OPTIONS.keys()
            ),
            help=(
                "Applicant's family or "
                "marital status."
            ),
        )

        alter = st.slider(
            "Age",
            min_value=18,
            max_value=75,
            value=30,
            step=1,
            help=(
                "Applicant's age in years."
            ),
        )

        pers_label = st.selectbox(
            "Personal Status / Gender",
            list(
                PERS_OPTIONS.keys()
            ),
            help=(
                "Encoded personal status information."
            ),
        )

    with col2:

        gastarb_label = st.selectbox(
            "Foreign Worker",
            list(
                GASTARB_OPTIONS.keys()
            ),
            help=(
                "Whether the applicant is classified "
                "as a foreign worker."
            ),
        )

        wohn_label = st.selectbox(
            "Housing Situation",
            list(
                WOHN_OPTIONS.keys()
            ),
            help=(
                "Applicant's current housing situation."
            ),
        )

        wohnzeit_label = st.selectbox(
            "Years at Current Residence",
            list(
                WOHNZEIT_OPTIONS.keys()
            ),
            help=(
                "How long the applicant has lived "
                "at their current residence."
            ),
        )


    # ========================================================
    # FINANCIAL / ASSET INFORMATION
    # ========================================================

    st.divider()

    st.subheader(
        "💰 Financial & Asset Information"
    )

    col1, col2 = st.columns(2)

    with col1:

        verm_label = st.selectbox(
            "Property / Asset Ownership",
            list(
                VERM_OPTIONS.keys()
            ),
            help=(
                "Type of property or assets "
                "owned by the applicant."
            ),
        )

        weitkred_label = st.selectbox(
            "Other Existing Credit",
            list(
                WEITKRED_OPTIONS.keys()
            ),
            help=(
                "Whether the applicant has credits "
                "from another bank or store."
            ),
        )

        bishkred_label = st.selectbox(
            "Number of Existing Credits",
            list(
                BISHKRED_OPTIONS.keys()
            ),
            help=(
                "Number of existing credits "
                "held by the applicant."
            ),
        )

    with col2:

        buerge_label = st.selectbox(
            "Guarantor / Co-applicant",
            list(
                BUERGE_OPTIONS.keys()
            ),
            help=(
                "Whether a guarantor or co-applicant "
                "is associated with the credit."
            ),
        )

        beruf_label = st.selectbox(
            "Employment / Skill Level",
            list(
                BERUF_OPTIONS.keys()
            ),
            help=(
                "Applicant's employment and "
                "professional skill level."
            ),
        )

        telef_label = st.selectbox(
            "Telephone",
            list(
                TELEF_OPTIONS.keys()
            ),
            help=(
                "Whether the applicant has "
                "a telephone number."
            ),
        )


    # ========================================================
    # SUBMIT
    # ========================================================

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Credit Risk",
        use_container_width=True,
    )


# ============================================================
# PREDICTION
# ============================================================

if submitted:

    # ========================================================
    # CONVERT HUMAN INPUTS TO MODEL VALUES
    # ========================================================

    input_data = {

        "laufkont":
            get_numeric_value(
                LAUFKONT_OPTIONS,
                laufkont_label
            ),

        "laufzeit":
            laufzeit,

        "moral":
            get_numeric_value(
                MORAL_OPTIONS,
                moral_label
            ),

        "verw":
            get_numeric_value(
                VERW_OPTIONS,
                verw_label
            ),

        "hoehe":
            hoehe,

        "sparkont":
            get_numeric_value(
                SPARKONT_OPTIONS,
                sparkont_label
            ),

        "beszeit":
            get_numeric_value(
                BESZEIT_OPTIONS,
                beszeit_label
            ),

        "rate":
            get_numeric_value(
                RATE_OPTIONS,
                rate_label
            ),

        "famges":
            get_numeric_value(
                FAMGES_OPTIONS,
                famges_label
            ),

        "buerge":
            get_numeric_value(
                BUERGE_OPTIONS,
                buerge_label
            ),

        "wohnzeit":
            get_numeric_value(
                WOHNZEIT_OPTIONS,
                wohnzeit_label
            ),

        "verm":
            get_numeric_value(
                VERM_OPTIONS,
                verm_label
            ),

        "alter":
            alter,

        "weitkred":
            get_numeric_value(
                WEITKRED_OPTIONS,
                weitkred_label
            ),

        "wohn":
            get_numeric_value(
                WOHN_OPTIONS,
                wohn_label
            ),

        "bishkred":
            get_numeric_value(
                BISHKRED_OPTIONS,
                bishkred_label
            ),

        "beruf":
            get_numeric_value(
                BERUF_OPTIONS,
                beruf_label
            ),

        "pers":
            get_numeric_value(
                PERS_OPTIONS,
                pers_label
            ),

        "telef":
            get_numeric_value(
                TELEF_OPTIONS,
                telef_label
            ),

        "gastarb":
            get_numeric_value(
                GASTARB_OPTIONS,
                gastarb_label
            ),

    }


    # ========================================================
    # CREATE INPUT DATAFRAME
    # ========================================================

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURE_ORDER,
    )


    # ========================================================
    # MODEL FEATURE ORDER
    # ========================================================

    try:

        if hasattr(
            model,
            "feature_names_in_"
        ):

            expected_features = list(
                model.feature_names_in_
            )

            input_df = input_df[
                expected_features
            ]

    except Exception:

        pass


    # ========================================================
    # RUN MODEL
    # ========================================================

    try:

        probability = model.predict_proba(
            input_df
        )[0][1]

        prediction = model.predict(
            input_df
        )[0]

        probability_percentage = (
            probability * 100
        )


        # ====================================================
        # RESULT
        # ====================================================

        st.divider()

        st.header(
            "📊 Credit Risk Assessment"
        )


        if prediction == 1:

            st.success(
                "### ✅ Lower Credit Risk"
            )

            st.write(
                """
                The model predicts that this applicant
                belongs to the **positive credit class**
                (`kredit = 1`).
                """
            )

        else:

            st.error(
                "### ⚠️ Higher Credit Risk"
            )

            st.write(
                """
                The model predicts that this applicant
                belongs to the **negative credit class**
                (`kredit = 0`).
                """
            )


        # ====================================================
        # PROBABILITY
        # ====================================================

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Model Probability",
                f"{probability_percentage:.2f}%"
            )

        with col2:

            st.metric(
                "Predicted Class",
                str(
                    int(prediction)
                )
            )


        st.progress(
            float(probability)
        )


        # ====================================================
        # HUMAN INTERPRETATION
        # ====================================================

        if probability >= 0.75:

            st.info(
                f"""
                The model estimates a
                **{probability_percentage:.1f}%**
                probability for the positive class.

                This represents a relatively strong
                model confidence in the prediction.
                """
            )

        elif probability >= 0.50:

            st.warning(
                f"""
                The model estimates a
                **{probability_percentage:.1f}%**
                probability for the positive class.

                This is a relatively moderate-confidence
                prediction.
                """
            )

        else:

            st.warning(
                f"""
                The model estimates a
                **{probability_percentage:.1f}%**
                probability for the positive class.

                The applicant is therefore classified
                as the negative class.
                """
            )


        # ====================================================
        # SHAP EXPLANATION — DAY 29
        # ====================================================

        st.divider()

        st.header(
            "🔎 Why did the model make this prediction?"
        )

        st.markdown(
            """
            SHAP explains how each applicant feature
            influenced the model's prediction.

            **Positive SHAP values** push the prediction
            toward the positive class.

            **Negative SHAP values** push the prediction
            away from the positive class.
            """
        )


        try:

            # Import only when explanation is requested.
            from explainer_engine import (
                explain_applicant,
                create_waterfall_plot,
            )


            # ------------------------------------------------
            # Generate explanation
            # ------------------------------------------------

            with st.spinner(
                "Generating explanation..."
            ):

                explanation_result = (
                    explain_applicant(
                        model=model,
                        input_df=input_df,
                    )
                )


            # ------------------------------------------------
            # SHAP WATERFALL
            # ------------------------------------------------

            waterfall_path = (
                create_waterfall_plot(
                    explanation_result
                )
            )


            st.subheader(
                "📈 Individual Applicant Explanation"
            )

            st.image(
                waterfall_path,
                use_container_width=True,
            )


            # ------------------------------------------------
            # TOP FEATURES
            # ------------------------------------------------

            explanation_df = (
                explanation_result[
                    "explanation_df"
                ].copy()
            )


            st.subheader(
                "📋 Feature Contributions"
            )


            # Top 5 features
            top_features = (
                explanation_df
                .head(5)
                .copy()
            )


            display_df = top_features[
                [
                    "Feature",
                    "Value",
                    "SHAP Value",
                ]
            ].copy()


            display_df[
                "Impact"
            ] = display_df[
                "SHAP Value"
            ].apply(
                lambda x:
                "⬆️ Pushes toward positive class"
                if x > 0
                else "⬇️ Pushes away from positive class"
            )


            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
            )


            # ------------------------------------------------
            # HUMAN-READABLE EXPLANATION
            # ------------------------------------------------

            st.subheader(
                "💡 What influenced the prediction?"
            )


            positive_features = (
                explanation_df[
                    explanation_df[
                        "SHAP Value"
                    ] > 0
                ]
                .head(3)
            )


            negative_features = (
                explanation_df[
                    explanation_df[
                        "SHAP Value"
                    ] < 0
                ]
                .head(3)
            )


            col1, col2 = st.columns(2)


            with col1:

                st.markdown(
                    "#### ⬆️ Factors pushing toward positive class"
                )

                if len(
                    positive_features
                ) == 0:

                    st.write(
                        "No major positive contributors."
                    )

                else:

                    for _, row in (
                        positive_features.iterrows()
                    ):

                        st.write(
                            f"**{row['Feature']}** "
                            f"→ SHAP "
                            f"{row['SHAP Value']:.4f}"
                        )


            with col2:

                st.markdown(
                    "#### ⬇️ Factors pushing away from positive class"
                )

                if len(
                    negative_features
                ) == 0:

                    st.write(
                        "No major negative contributors."
                    )

                else:

                    for _, row in (
                        negative_features.iterrows()
                    ):

                        st.write(
                            f"**{row['Feature']}** "
                            f"→ SHAP "
                            f"{row['SHAP Value']:.4f}"
                        )


            # ------------------------------------------------
            # TECHNICAL SHAP DETAILS
            # ------------------------------------------------

            with st.expander(
                "🔧 View technical SHAP details"
            ):

                st.write(
                    "**SHAP base value:**",
                    f"{explanation_result['base_value']:.4f}"
                )

                st.write(
                    "**Production model:**",
                    explanation_result[
                        "model_name"
                    ]
                )

                st.write(
                    "**SHAP probability target:**",
                    "Class 1"
                )

                st.dataframe(
                    explanation_df[
                        [
                            "Feature",
                            "Value",
                            "SHAP Value",
                            "Absolute SHAP",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )


        except Exception as shap_error:

            st.warning(
                """
                The credit-risk prediction was generated
                successfully, but the SHAP explanation
                could not be generated.
                """
            )

            with st.expander(
                "View SHAP technical error"
            ):

                st.exception(
                    shap_error
                )


        # ====================================================
        # TECHNICAL MODEL DETAILS
        # ====================================================

        st.divider()

        with st.expander(
            "🔧 View technical model details"
        ):

            st.write(
                "**Production model:**",
                type(model).__name__
            )

            st.write(
                "**Predicted class:**",
                int(prediction)
            )

            st.write(
                "**Positive-class probability:**",
                f"{probability:.4f}"
            )

            st.write(
                "**Number of input features:**",
                len(
                    input_df.columns
                )
            )

            st.dataframe(
                input_df,
                use_container_width=True,
            )


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except Exception as e:

        st.error(
            "Unable to generate the credit-risk prediction."
        )

        st.write(
            """
            This usually means that the input feature
            structure does not match the saved production
            model.
            """
        )

        with st.expander(
            "View technical error"
        ):

            st.exception(e)