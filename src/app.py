import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "credit_risk_model.pkl",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #666;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 0.5rem;
    }

    .info-card {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f7f9fc;
        border: 1px solid #e5e7eb;
        margin-bottom: 1rem;
    }

    .risk-card {
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        margin-top: 1rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD PRODUCTION MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        st.error(
            f"Production model not found:\n{MODEL_PATH}"
        )

        st.stop()

    return joblib.load(MODEL_PATH)


model = load_model()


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
# HUMAN-READABLE FEATURE INFORMATION
# ============================================================

FEATURE_INFO = {

    "laufkont": {
        "name": "Checking Account Status",
        "description": (
            "Shows the applicant's current checking-account "
            "status. A stronger account balance generally "
            "indicates better short-term financial stability."
        ),
        "effect": (
            "Better account status can indicate greater "
            "ability to manage repayments."
        ),
    },

    "laufzeit": {
        "name": "Credit Duration",
        "description": (
            "The length of the requested loan in months."
        ),
        "effect": (
            "Longer repayment periods can reduce monthly "
            "payments but keep the borrower in debt for longer."
        ),
    },

    "moral": {
        "name": "Credit History",
        "description": (
            "Describes how the applicant handled previous "
            "credit obligations."
        ),
        "effect": (
            "A stronger repayment history generally indicates "
            "lower historical credit risk."
        ),
    },

    "verw": {
        "name": "Credit Purpose / Asset Type",
        "description": (
            "Represents the purpose or asset associated "
            "with the credit."
        ),
        "effect": (
            "Different purposes can have different historical "
            "risk patterns in the training data."
        ),
    },

    "hoehe": {
        "name": "Credit Amount",
        "description": (
            "The amount of money requested by the applicant."
        ),
        "effect": (
            "Larger credit amounts can increase the financial "
            "obligation of the borrower."
        ),
    },

    "sparkont": {
        "name": "Savings Account Status",
        "description": (
            "Represents the approximate amount of savings "
            "available to the applicant."
        ),
        "effect": (
            "Higher savings can provide a financial buffer "
            "for unexpected expenses or repayments."
        ),
    },

    "beszeit": {
        "name": "Employment Duration",
        "description": (
            "How long the applicant has been employed."
        ),
        "effect": (
            "Longer employment history can indicate more "
            "stable income."
        ),
    },

    "rate": {
        "name": "Installment Rate",
        "description": (
            "The percentage of disposable income used for "
            "credit installments."
        ),
        "effect": (
            "A higher installment burden can make repayment "
            "more difficult."
        ),
    },

    "famges": {
        "name": "Family / Marital Status",
        "description": (
            "Represents the applicant's family or marital status."
        ),
        "effect": (
            "The model learns historical relationships between "
            "family status and repayment outcomes."
        ),
    },

    "buerge": {
        "name": "Guarantor / Co-applicant",
        "description": (
            "Shows whether another person supports the credit "
            "application as a guarantor or co-applicant."
        ),
        "effect": (
            "Additional repayment support may influence "
            "historical credit-risk patterns."
        ),
    },

    "wohnzeit": {
        "name": "Years at Current Residence",
        "description": (
            "How long the applicant has lived at the current residence."
        ),
        "effect": (
            "Longer residence history can be associated with "
            "greater stability."
        ),
    },

    "verm": {
        "name": "Property / Asset Ownership",
        "description": (
            "Describes the type of property or assets owned "
            "by the applicant."
        ),
        "effect": (
            "Asset ownership can provide an indication of "
            "financial stability."
        ),
    },

    "alter": {
        "name": "Age",
        "description": (
            "The applicant's age in years."
        ),
        "effect": (
            "Age may capture different historical financial "
            "and repayment patterns in the dataset."
        ),
    },

    "weitkred": {
        "name": "Other Existing Credit",
        "description": (
            "Indicates whether the applicant has credit "
            "from another bank or store."
        ),
        "effect": (
            "Additional credit obligations can affect "
            "overall repayment capacity."
        ),
    },

    "wohn": {
        "name": "Housing Situation",
        "description": (
            "Describes whether the applicant rents, owns, "
            "or lives in accommodation without rent."
        ),
        "effect": (
            "Housing situation can provide information about "
            "financial stability and recurring expenses."
        ),
    },

    "bishkred": {
        "name": "Number of Existing Credits",
        "description": (
            "Approximate number of existing credit accounts."
        ),
        "effect": (
            "More existing credit obligations can increase "
            "financial burden."
        ),
    },

    "beruf": {
        "name": "Employment / Skill Level",
        "description": (
            "Represents the applicant's employment and "
            "professional skill category."
        ),
        "effect": (
            "Employment characteristics can act as an indicator "
            "of income stability."
        ),
    },

    "pers": {
        "name": "Personal Status",
        "description": (
            "Encoded personal-status information from the dataset."
        ),
        "effect": (
            "The model can identify historical relationships "
            "between this variable and repayment outcomes."
        ),
    },

    "telef": {
        "name": "Telephone Availability",
        "description": (
            "Indicates whether the applicant has a telephone."
        ),
        "effect": (
            "This is a historical dataset feature and should "
            "not be interpreted as a direct measure of creditworthiness."
        ),
    },

    "gastarb": {
        "name": "Foreign Worker Status",
        "description": (
            "Indicates whether the applicant is classified "
            "as a foreign worker in the dataset."
        ),
        "effect": (
            "This feature represents a historical relationship "
            "in the training data and should not be interpreted "
            "as a standalone reason for approval or rejection."
        ),
    },
}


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
# SHAP CACHE
# ============================================================

@st.cache_resource
def create_shap_explainer():

    try:

        actual_model = model

        if hasattr(model, "named_steps"):

            actual_model = model.named_steps["model"]

        model_name = actual_model.__class__.__name__

        if model_name in [
            "RandomForestClassifier",
            "GradientBoostingClassifier",
        ]:

            return shap.TreeExplainer(
                actual_model
            )

        if model_name == "LogisticRegression":

            return shap.LinearExplainer(
                actual_model,
                np.zeros(
                    (
                        1,
                        len(FEATURE_ORDER)
                    )
                )
            )

    except Exception:

        return None

    return None


# ============================================================
# TRANSFORM INPUT FOR SHAP
# ============================================================

def transform_for_shap(input_df):

    if not hasattr(model, "named_steps"):
        return input_df

    transformed = input_df.copy()

    for name, step in model.named_steps.items():

        if name == "model":
            continue

        transformed = step.transform(
            transformed
        )

    return transformed


# ============================================================
# GENERATE SHAP EXPLANATION
# ============================================================

def get_local_shap_values(input_df):

    try:

        explainer = create_shap_explainer()

        if explainer is None:
            return None

        transformed = transform_for_shap(
            input_df
        )

        shap_output = explainer(
            transformed
        )

        values = shap_output.values

        if values.ndim == 3:
            values = values[0, :, 1]

        else:
            values = values[0]

        return pd.DataFrame(
            {
                "Feature": FEATURE_ORDER,
                "SHAP Value": values,
            }
        )

    except Exception:

        return None


# ============================================================
# HELPER
# ============================================================

def get_numeric_value(
    options,
    selected_label
):

    return options[selected_label]


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">💳 Credit Risk Prediction</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Understand an applicant's predicted credit risk using
    a machine learning model trained on historical credit data.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HOW IT WORKS
# ============================================================

with st.expander(
    "ℹ️ How does this application work?"
):

    st.markdown(
        """
        ### Simple explanation

        **1. You enter applicant information**

        The form below asks about financial history,
        employment, credit obligations, housing and other
        characteristics.

        **2. The machine learning model evaluates the information**

        Your answers are converted into the numerical format
        expected by the trained model.

        **3. The model produces a probability**

        The probability represents how strongly the model
        associates the applicant with the positive class
        (`kredit = 1`) in the training dataset.

        **4. SHAP explains the prediction**

        After prediction, the application shows which features
        contributed most strongly toward the model's prediction.

        > Important: This is a machine-learning prediction,
        > not a guaranteed lending decision.
        """
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📋 Applicant Information")

st.sidebar.markdown(
    """
    Use the form to describe the applicant.

    **Tip:** Hover over the **ⓘ** icons beside fields to
    understand what each feature represents.
    """
)


# ============================================================
# FORM
# ============================================================

with st.form("credit_risk_form"):

    # ========================================================
    # CREDIT INFORMATION
    # ========================================================

    st.markdown(
        '<div class="section-title">🏦 Credit Information</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Information about the requested credit and previous credit history."
    )

    col1, col2 = st.columns(2)

    with col1:

        laufkont_label = st.selectbox(
            "Checking Account Status",
            list(LAUFKONT_OPTIONS.keys()),
            help=FEATURE_INFO["laufkont"]["description"],
        )

        laufzeit = st.slider(
            "Credit Duration (months)",
            min_value=4,
            max_value=72,
            value=18,
            step=1,
            help=FEATURE_INFO["laufzeit"]["description"],
        )

        moral_label = st.selectbox(
            "Credit History",
            list(MORAL_OPTIONS.keys()),
            help=FEATURE_INFO["moral"]["description"],
        )

        verw_label = st.selectbox(
            "Credit Purpose / Asset Type",
            list(VERW_OPTIONS.keys()),
            help=FEATURE_INFO["verw"]["description"],
        )

    with col2:

        hoehe = st.number_input(
            "Credit Amount (DM)",
            min_value=250,
            max_value=20000,
            value=2500,
            step=50,
            help=FEATURE_INFO["hoehe"]["description"],
        )

        sparkont_label = st.selectbox(
            "Savings Account Status",
            list(SPARKONT_OPTIONS.keys()),
            help=FEATURE_INFO["sparkont"]["description"],
        )

        beszeit_label = st.selectbox(
            "Employment Duration",
            list(BESZEIT_OPTIONS.keys()),
            help=FEATURE_INFO["beszeit"]["description"],
        )

        rate_label = st.selectbox(
            "Installment Rate",
            list(RATE_OPTIONS.keys()),
            help=FEATURE_INFO["rate"]["description"],
        )


    # ========================================================
    # PERSONAL INFORMATION
    # ========================================================

    st.divider()

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Basic demographic and residential information used by the model."
    )

    col1, col2 = st.columns(2)

    with col1:

        famges_label = st.selectbox(
            "Family / Marital Status",
            list(FAMGES_OPTIONS.keys()),
            help=FEATURE_INFO["famges"]["description"],
        )

        alter = st.slider(
            "Age",
            min_value=18,
            max_value=75,
            value=30,
            step=1,
            help=FEATURE_INFO["alter"]["description"],
        )

        pers_label = st.selectbox(
            "Personal Status",
            list(PERS_OPTIONS.keys()),
            help=FEATURE_INFO["pers"]["description"],
        )

    with col2:

        gastarb_label = st.selectbox(
            "Foreign Worker Status",
            list(GASTARB_OPTIONS.keys()),
            help=FEATURE_INFO["gastarb"]["description"],
        )

        wohn_label = st.selectbox(
            "Housing Situation",
            list(WOHN_OPTIONS.keys()),
            help=FEATURE_INFO["wohn"]["description"],
        )

        wohnzeit_label = st.selectbox(
            "Years at Current Residence",
            list(WOHNZEIT_OPTIONS.keys()),
            help=FEATURE_INFO["wohnzeit"]["description"],
        )


    # ========================================================
    # FINANCIAL / ASSET INFORMATION
    # ========================================================

    st.divider()

    st.markdown(
        '<div class="section-title">💰 Financial & Asset Information</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Information about assets, existing obligations and employment."
    )

    col1, col2 = st.columns(2)

    with col1:

        verm_label = st.selectbox(
            "Property / Asset Ownership",
            list(VERM_OPTIONS.keys()),
            help=FEATURE_INFO["verm"]["description"],
        )

        weitkred_label = st.selectbox(
            "Other Existing Credit",
            list(WEITKRED_OPTIONS.keys()),
            help=FEATURE_INFO["weitkred"]["description"],
        )

        bishkred_label = st.selectbox(
            "Number of Existing Credits",
            list(BISHKRED_OPTIONS.keys()),
            help=FEATURE_INFO["bishkred"]["description"],
        )

    with col2:

        buerge_label = st.selectbox(
            "Guarantor / Co-applicant",
            list(BUERGE_OPTIONS.keys()),
            help=FEATURE_INFO["buerge"]["description"],
        )

        beruf_label = st.selectbox(
            "Employment / Skill Level",
            list(BERUF_OPTIONS.keys()),
            help=FEATURE_INFO["beruf"]["description"],
        )

        telef_label = st.selectbox(
            "Telephone Availability",
            list(TELEF_OPTIONS.keys()),
            help=FEATURE_INFO["telef"]["description"],
        )


    # ========================================================
    # SUBMIT
    # ========================================================

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Assess Credit Risk",
        use_container_width=True,
    )


# ============================================================
# PREDICTION
# ============================================================

if submitted:

    # ========================================================
    # CONVERT USER INPUTS
    # ========================================================

    input_data = {

        "laufkont": get_numeric_value(
            LAUFKONT_OPTIONS,
            laufkont_label
        ),

        "laufzeit": laufzeit,

        "moral": get_numeric_value(
            MORAL_OPTIONS,
            moral_label
        ),

        "verw": get_numeric_value(
            VERW_OPTIONS,
            verw_label
        ),

        "hoehe": hoehe,

        "sparkont": get_numeric_value(
            SPARKONT_OPTIONS,
            sparkont_label
        ),

        "beszeit": get_numeric_value(
            BESZEIT_OPTIONS,
            beszeit_label
        ),

        "rate": get_numeric_value(
            RATE_OPTIONS,
            rate_label
        ),

        "famges": get_numeric_value(
            FAMGES_OPTIONS,
            famges_label
        ),

        "buerge": get_numeric_value(
            BUERGE_OPTIONS,
            buerge_label
        ),

        "wohnzeit": get_numeric_value(
            WOHNZEIT_OPTIONS,
            wohnzeit_label
        ),

        "verm": get_numeric_value(
            VERM_OPTIONS,
            verm_label
        ),

        "alter": alter,

        "weitkred": get_numeric_value(
            WEITKRED_OPTIONS,
            weitkred_label
        ),

        "wohn": get_numeric_value(
            WOHN_OPTIONS,
            wohn_label
        ),

        "bishkred": get_numeric_value(
            BISHKRED_OPTIONS,
            bishkred_label
        ),

        "beruf": get_numeric_value(
            BERUF_OPTIONS,
            beruf_label
        ),

        "pers": get_numeric_value(
            PERS_OPTIONS,
            pers_label
        ),

        "telef": get_numeric_value(
            TELEF_OPTIONS,
            telef_label
        ),

        "gastarb": get_numeric_value(
            GASTARB_OPTIONS,
            gastarb_label
        ),
    }


    # ========================================================
    # DATAFRAME
    # ========================================================

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURE_ORDER,
    )


    # ========================================================
    # MODEL FEATURE ORDER
    # ========================================================

    if hasattr(model, "feature_names_in_"):

        expected_features = list(
            model.feature_names_in_
        )

        input_df = input_df[
            expected_features
        ]


    # ========================================================
    # PREDICTION
    # ========================================================

    try:

        probability = model.predict_proba(
            input_df
        )[0][1]

        prediction = model.predict(
            input_df
        )[0]

        probability_percentage = probability * 100


        # ====================================================
        # RESULT HEADER
        # ====================================================

        st.divider()

        st.header("📊 Credit Risk Assessment")

        if prediction == 1:

            st.success(
                "### ✅ Positive Credit Class"
            )

            st.write(
                """
                The model predicts that the applicant belongs
                to the **positive credit class (`kredit = 1`)**.
                """
            )

        else:

            st.error(
                "### ⚠️ Negative Credit Class"
            )

            st.write(
                """
                The model predicts that the applicant belongs
                to the **negative credit class (`kredit = 0`)**.
                """
            )


        # ====================================================
        # PROBABILITY
        # ====================================================

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Positive-Class Probability",
                f"{probability_percentage:.1f}%"
            )

        with col2:

            st.metric(
                "Predicted Class",
                str(int(prediction))
            )

        with col3:

            if probability >= 0.75:
                confidence = "Higher"

            elif probability >= 0.50:
                confidence = "Moderate"

            else:
                confidence = "Lower"

            st.metric(
                "Model Confidence",
                confidence
            )


        st.progress(
            float(probability)
        )


        # ====================================================
        # EXPLAIN PROBABILITY
        # ====================================================

        if probability >= 0.75:

            st.info(
                f"""
                The model assigns a **{probability_percentage:.1f}%**
                probability to the positive class.

                This is a relatively strong model signal.
                However, probability is not a guarantee of the
                applicant's actual future repayment behavior.
                """
            )

        elif probability >= 0.50:

            st.warning(
                f"""
                The model assigns a **{probability_percentage:.1f}%**
                probability to the positive class.

                The prediction is relatively close to the
                classification boundary, so this should be
                considered a moderate-confidence result.
                """
            )

        else:

            st.warning(
                f"""
                The model assigns only a **{probability_percentage:.1f}%**
                probability to the positive class.

                The model therefore predicts the negative class.
                """
            )


        # ====================================================
        # WHAT AFFECTED THE RESULT?
        # ====================================================

        st.divider()

        st.header("🔎 Why did the model make this prediction?")

        st.write(
            """
            The explanation below uses **SHAP (SHapley Additive
            exPlanations)**.

            SHAP estimates how much each feature contributed to
            this particular prediction.

            **Positive SHAP contribution** → pushes the prediction
            toward the positive class.

            **Negative SHAP contribution** → pushes the prediction
            away from the positive class.

            A larger absolute SHAP value means a stronger influence
            on this particular prediction.
            """
        )


        # ====================================================
        # SHAP EXPLANATION
        # ====================================================

        shap_df = get_local_shap_values(
            input_df
        )


        if shap_df is not None:

            shap_df["Feature Name"] = shap_df[
                "Feature"
            ].map(
                lambda x:
                FEATURE_INFO.get(
                    x,
                    {}
                ).get(
                    "name",
                    x
                )
            )

            shap_df["Absolute Impact"] = (
                shap_df["SHAP Value"].abs()
            )

            shap_df = shap_df.sort_values(
                "Absolute Impact",
                ascending=False
            )


            # ------------------------------------------------
            # TOP FEATURES
            # ------------------------------------------------

            st.subheader(
                "Top factors influencing this prediction"
            )

            top_features = shap_df.head(5)


            for _, row in top_features.iterrows():

                feature = row["Feature"]

                feature_name = row[
                    "Feature Name"
                ]

                shap_value = row[
                    "SHAP Value"
                ]

                description = FEATURE_INFO.get(
                    feature,
                    {}
                ).get(
                    "effect",
                    ""
                )


                if shap_value >= 0:

                    st.markdown(
                        f"""
                        **⬆️ {feature_name}**

                        This feature pushed the model
                        **toward the positive class**.

                        **SHAP contribution:** `{shap_value:+.4f}`

                        {description}
                        """
                    )

                else:

                    st.markdown(
                        f"""
                        **⬇️ {feature_name}**

                        This feature pushed the model
                        **away from the positive class**.

                        **SHAP contribution:** `{shap_value:+.4f}`

                        {description}
                        """
                    )


            # ------------------------------------------------
            # SHAP BAR CHART
            # ------------------------------------------------

            st.subheader(
                "Feature impact overview"
            )

            plot_df = shap_df.head(10).copy()

            plot_df = plot_df.sort_values(
                "SHAP Value"
            )

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            ax.barh(
                plot_df["Feature Name"],
                plot_df["SHAP Value"]
            )

            ax.axvline(
                0,
                linewidth=1
            )

            ax.set_xlabel(
                "SHAP contribution"
            )

            ax.set_ylabel(
                "Feature"
            )

            ax.set_title(
                "How individual features influenced the prediction"
            )

            plt.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)


            # ------------------------------------------------
            # DETAILED TABLE
            # ------------------------------------------------

            with st.expander(
                "📋 View detailed feature contributions"
            ):

                display_df = shap_df[
                    [
                        "Feature Name",
                        "SHAP Value",
                        "Absolute Impact",
                    ]
                ].copy()

                display_df.columns = [
                    "Feature",
                    "SHAP Contribution",
                    "Impact Magnitude",
                ]

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                )


        else:

            st.warning(
                """
                A SHAP explanation could not be generated
                for this prediction. The prediction itself
                was completed successfully.
                """
            )


        # ====================================================
        # INPUT SUMMARY
        # ====================================================

        st.divider()

        st.header("📝 Applicant Summary")

        summary_data = {

            "Checking Account":
                laufkont_label,

            "Credit Duration":
                f"{laufzeit} months",

            "Credit History":
                moral_label,

            "Credit Amount":
                f"{hoehe} DM",

            "Savings":
                sparkont_label,

            "Employment Duration":
                beszeit_label,

            "Installment Rate":
                rate_label,

            "Age":
                f"{alter} years",

            "Housing":
                wohn_label,

            "Existing Credits":
                bishkred_label,

            "Employment":
                beruf_label,

        }

        summary_df = pd.DataFrame(
            summary_data.items(),
            columns=[
                "Information",
                "Applicant Value",
            ]
        )

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True,
        )


        # ====================================================
        # TECHNICAL DETAILS
        # ====================================================

        with st.expander(
            "🔧 Technical model details"
        ):

            st.write(
                "**Production model:**",
                type(
                    model.named_steps["model"]
                    if hasattr(model, "named_steps")
                    else model
                ).__name__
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
                "**Input features:**",
                len(input_df.columns)
            )

            st.write(
                "**SHAP explanation:**",
                "Available"
                if shap_df is not None
                else "Unavailable"
            )

            st.dataframe(
                input_df,
                use_container_width=True,
            )


        # ====================================================
        # DISCLAIMER
        # ====================================================

        st.divider()

        st.caption(
            """
            ⚠️ **Disclaimer:** This application is an educational
            machine-learning project. The prediction represents
            a statistical model output based on historical data.
            It should not be treated as a real-world financial,
            lending, or credit decision.
            """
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
            The model could not process the submitted
            applicant information. This may be caused by
            a mismatch between the input structure and the
            saved production model.
            """
        )

        with st.expander(
            "🔧 View technical error"
        ):

            st.exception(e)