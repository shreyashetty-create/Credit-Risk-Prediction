import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st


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

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "credit_risk_model.pkl"
)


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
# HUMAN-READABLE FEATURE NAMES
# ============================================================

FEATURE_LABELS = {

    "laufkont": "Checking Account Status",
    "laufzeit": "Credit Duration",
    "moral": "Credit History",
    "verw": "Purpose / Asset Type",
    "hoehe": "Credit Amount",
    "sparkont": "Savings Account",
    "beszeit": "Employment Duration",
    "rate": "Installment Rate",
    "famges": "Family / Marital Status",
    "buerge": "Guarantor / Co-applicant",
    "wohnzeit": "Years at Current Residence",
    "verm": "Property / Asset Ownership",
    "alter": "Age",
    "weitkred": "Other Existing Credit",
    "wohn": "Housing Situation",
    "bishkred": "Number of Existing Credits",
    "beruf": "Employment / Skill Level",
    "pers": "Personal Status / Gender",
    "telef": "Telephone",
    "gastarb": "Foreign Worker",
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
# HELPER
# ============================================================

def get_numeric_value(options, selected_label):

    return options[selected_label]


# ============================================================
# LOAD MODEL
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
# SHAP EXPLAINER
# ============================================================

@st.cache_resource
def create_shap_explainer():

    # --------------------------------------------------------
    # Identify actual model inside pipeline
    # --------------------------------------------------------

    if hasattr(model, "named_steps"):

        actual_model = model.named_steps.get("model")

    else:

        actual_model = model

    model_name = actual_model.__class__.__name__

    # --------------------------------------------------------
    # Random Forest / Gradient Boosting
    # --------------------------------------------------------

    if model_name in [
        "RandomForestClassifier",
        "GradientBoostingClassifier",
    ]:

        return shap.TreeExplainer(
            actual_model
        )

    # --------------------------------------------------------
    # Logistic Regression
    # --------------------------------------------------------

    elif model_name == "LogisticRegression":

        return None

    return None


# ============================================================
# TRANSFORM DATA FOR SHAP
# ============================================================

def transform_for_shap(input_df):

    if hasattr(model, "named_steps"):

        X_transformed = input_df.copy()

        for name, step in model.named_steps.items():

            if name != "model":

                X_transformed = step.transform(
                    X_transformed
                )

    else:

        X_transformed = input_df.copy()

    return X_transformed


# ============================================================
# DYNAMIC SHAP EXPLANATION
# ============================================================

def generate_dynamic_shap(input_df):

    """
    Generate SHAP explanation for the exact applicant
    currently entered in the Streamlit interface.
    """

    actual_model = (
        model.named_steps["model"]
        if hasattr(model, "named_steps")
        else model
    )

    model_name = actual_model.__class__.__name__

    X_transformed = transform_for_shap(
        input_df
    )

    # --------------------------------------------------------
    # Random Forest / Gradient Boosting
    # --------------------------------------------------------

    if model_name in [
        "RandomForestClassifier",
        "GradientBoostingClassifier",
    ]:

        explainer = create_shap_explainer()

        shap_result = explainer(
            X_transformed
        )

        values = shap_result.values

        # Some SHAP versions return:
        # (samples, features, classes)

        if values.ndim == 3:

            values = values[
                0,
                :,
                1
            ]

            base_value = shap_result.base_values[
                0,
                1
            ]

        else:

            values = values[0]

            base_value = shap_result.base_values[0]

            if hasattr(base_value, "__len__"):

                base_value = base_value[1]

        return values, base_value

    # --------------------------------------------------------
    # Logistic Regression fallback
    # --------------------------------------------------------

    elif model_name == "LogisticRegression":

        explainer = shap.LinearExplainer(
            actual_model,
            X_transformed
        )

        shap_result = explainer(
            X_transformed
        )

        values = shap_result.values[0]

        base_value = shap_result.base_values[0]

        if hasattr(base_value, "__len__"):

            base_value = base_value[1]

        return values, base_value

    else:

        raise ValueError(
            f"SHAP explanation not supported for {model_name}"
        )


# ============================================================
# COUNTERFACTUAL SUGGESTION ENGINE
# ============================================================

def generate_counterfactual_suggestions(
    model,
    input_df,
    current_probability
):

    """
    Test controlled changes to selected applicant features
    and return changes that improve the positive-class
    probability.

    The model itself determines whether a change improves
    the prediction.
    """

    suggestions = []

    candidate_changes = {

        "hoehe": {
            "label": "Credit Amount",
            "values": [
                max(
                    250,
                    int(
                        input_df.iloc[0]["hoehe"] * 0.90
                    )
                ),
                max(
                    250,
                    int(
                        input_df.iloc[0]["hoehe"] * 0.80
                    )
                ),
            ],
        },

        "laufzeit": {
            "label": "Credit Duration",
            "values": [
                max(
                    4,
                    int(
                        input_df.iloc[0]["laufzeit"]
                    ) - 6
                ),
                max(
                    4,
                    int(
                        input_df.iloc[0]["laufzeit"]
                    ) - 12
                ),
            ],
        },

        "sparkont": {
            "label": "Savings Account",
            "values": [2, 3, 4, 5],
        },

        "beszeit": {
            "label": "Employment Duration",
            "values": [2, 3, 4, 5],
        },

        "moral": {
            "label": "Credit History",
            "values": [1, 2, 3, 4, 5],
        },
    }

    for feature, config in candidate_changes.items():

        current_value = input_df.iloc[0][feature]

        best_probability = current_probability
        best_value = current_value

        for new_value in config["values"]:

            if new_value == current_value:

                continue

            test_df = input_df.copy()

            test_df.loc[
                test_df.index[0],
                feature
            ] = new_value

            try:

                new_probability = model.predict_proba(
                    test_df
                )[0][1]

            except Exception:

                continue

            if new_probability > best_probability:

                best_probability = new_probability
                best_value = new_value

        if best_value != current_value:

            improvement = (
                best_probability
                - current_probability
            )

            suggestions.append({

                "feature": feature,

                "label": config["label"],

                "current_value": current_value,

                "suggested_value": best_value,

                "current_probability":
                    current_probability,

                "new_probability":
                    best_probability,

                "improvement":
                    improvement,
            })

    suggestions.sort(
        key=lambda x: x["improvement"],
        reverse=True
    )

    return suggestions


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
    information below. The trained machine learning
    model will estimate the probability of the
    applicant belonging to the positive credit class.
    """
)

st.info(
    """
    **How this application works**

    1. Enter the applicant's information.
    2. The model evaluates the applicant using 20 features.
    3. A probability is produced.
    4. SHAP explains which features influenced the prediction.
    5. If appropriate, the application can suggest
       controlled changes that may improve the model's
       predicted probability.

    The suggestions are **model-based what-if scenarios**,
    not financial advice.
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
    Select the option that best describes the applicant.

    You do not need to know the numerical codes used
    internally by the machine learning model.
    """
)


# ============================================================
# APPLICATION FORM
# ============================================================

with st.form("credit_risk_form"):

    # ========================================================
    # CREDIT INFORMATION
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
                "Describes the applicant's current "
                "checking account status."
            ),
        )

        laufzeit = st.slider(
            "Credit Duration (months)",
            min_value=4,
            max_value=72,
            value=18,
            step=1,
            help=(
                "How long the applicant will take "
                "to repay the credit."
            ),
        )

        moral_label = st.selectbox(
            "Credit History",
            list(
                MORAL_OPTIONS.keys()
            ),
            help=(
                "Describes how the applicant handled "
                "previous credit obligations."
            ),
        )

        verw_label = st.selectbox(
            "Purpose / Asset Type",
            list(
                VERW_OPTIONS.keys()
            ),
            help=(
                "Main purpose or asset associated "
                "with the requested credit."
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
                "Amount of credit being requested."
            ),
        )

        sparkont_label = st.selectbox(
            "Savings Account Status",
            list(
                SPARKONT_OPTIONS.keys()
            ),
            help=(
                "Approximate savings available "
                "to the applicant."
            ),
        )

        beszeit_label = st.selectbox(
            "Employment Duration",
            list(
                BESZEIT_OPTIONS.keys()
            ),
            help=(
                "How long the applicant has been "
                "employed."
            ),
        )

        rate_label = st.selectbox(
            "Installment Rate",
            list(
                RATE_OPTIONS.keys()
            ),
            help=(
                "Approximate percentage of disposable "
                "income used for installments."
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
                "Applicant's family or marital status."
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
                "Encoded personal-status information "
                "used by the dataset."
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
                "as a foreign worker in the dataset."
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
                "Type of property or assets owned "
                "by the applicant."
            ),
        )

        weitkred_label = st.selectbox(
            "Other Existing Credit",
            list(
                WEITKRED_OPTIONS.keys()
            ),
            help=(
                "Whether the applicant has credit "
                "from another bank or store."
            ),
        )

        bishkred_label = st.selectbox(
            "Number of Existing Credits",
            list(
                BISHKRED_OPTIONS.keys()
            ),
            help=(
                "Number of existing credit agreements."
            ),
        )

    with col2:

        buerge_label = st.selectbox(
            "Guarantor / Co-applicant",
            list(
                BUERGE_OPTIONS.keys()
            ),
            help=(
                "Whether another person guarantees "
                "or shares responsibility for the credit."
            ),
        )

        beruf_label = st.selectbox(
            "Employment / Skill Level",
            list(
                BERUF_OPTIONS.keys()
            ),
            help=(
                "Applicant's employment and professional "
                "skill category."
            ),
        )

        telef_label = st.selectbox(
            "Telephone",
            list(
                TELEF_OPTIONS.keys()
            ),
            help=(
                "Whether the applicant has a telephone."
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
    # CREATE DATAFRAME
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
    # MODEL PREDICTION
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
                "### ✅ Positive Credit Class"
            )

            st.write(
                """
                The model predicts that this applicant
                belongs to the **positive credit class
                (`kredit = 1`)**.
                """
            )

        else:

            st.error(
                "### ⚠️ Negative Credit Class"
            )

            st.write(
                """
                The model predicts that this applicant
                belongs to the **negative credit class
                (`kredit = 0`)**.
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
        # HUMAN-READABLE INTERPRETATION
        # ====================================================

        if probability >= 0.75:

            st.info(
                f"""
                The model estimates a **{probability_percentage:.1f}%**
                probability for the positive credit class.

                This is a relatively strong model
                confidence level.
                """
            )

        elif probability >= 0.50:

            st.warning(
                f"""
                The model estimates a **{probability_percentage:.1f}%**
                probability for the positive credit class.

                This is a relatively moderate-confidence
                prediction.
                """
            )

        else:

            st.warning(
                f"""
                The model estimates a **{probability_percentage:.1f}%**
                probability for the positive credit class.

                The applicant is classified as the
                negative class.
                """
            )


        # ====================================================
        # SHAP EXPLANATION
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

            The explanation below is generated specifically
            for **this applicant's inputs**.
            """
        )


        # ====================================================
        # DYNAMIC SHAP
        # ====================================================

        with st.spinner(
            "Generating explanation for this applicant..."
        ):

            shap_values, shap_base_value = (
                generate_dynamic_shap(
                    input_df
                )
            )


        # ====================================================
        # SHAP CONTRIBUTION TABLE
        # ====================================================

        shap_df = pd.DataFrame({

            "Feature": [
                FEATURE_LABELS.get(
                    feature,
                    feature
                )
                for feature in input_df.columns
            ],

            "Value": [
                input_df.iloc[0][feature]
                for feature in input_df.columns
            ],

            "SHAP Value": shap_values,
        })


        shap_df["Absolute SHAP"] = (
            shap_df["SHAP Value"]
            .abs()
        )


        shap_df = shap_df.sort_values(
            "Absolute SHAP",
            ascending=False
        )


        # ====================================================
        # INDIVIDUAL APPLICANT EXPLANATION
        # ====================================================

        st.subheader(
            "📈 Individual Applicant Explanation"
        )

        st.caption(
            """
            Features at the top have the strongest
            influence on this applicant's prediction.
            """
        )


        # ====================================================
        # TOP FEATURES
        # ====================================================

        top_positive = (
            shap_df[
                shap_df["SHAP Value"] > 0
            ]
            .head(5)
        )

        top_negative = (
            shap_df[
                shap_df["SHAP Value"] < 0
            ]
            .sort_values(
                "SHAP Value"
            )
            .head(5)
        )


        col1, col2 = st.columns(2)


        # ----------------------------------------------------
        # POSITIVE CONTRIBUTIONS
        # ----------------------------------------------------

        with col1:

            st.markdown(
                "### 🟢 Pushing toward positive class"
            )

            if len(top_positive) == 0:

                st.write(
                    "No strong positive contributions."
                )

            else:

                for _, row in top_positive.iterrows():

                    st.write(
                        f"**{row['Feature']}**"
                    )

                    st.caption(
                        f"SHAP contribution: "
                        f"+{row['SHAP Value']:.4f}"
                    )


        # ----------------------------------------------------
        # NEGATIVE CONTRIBUTIONS
        # ----------------------------------------------------

        with col2:

            st.markdown(
                "### 🔴 Pushing away from positive class"
            )

            if len(top_negative) == 0:

                st.write(
                    "No strong negative contributions."
                )

            else:

                for _, row in top_negative.iterrows():

                    st.write(
                        f"**{row['Feature']}**"
                    )

                    st.caption(
                        f"SHAP contribution: "
                        f"{row['SHAP Value']:.4f}"
                    )


        # ====================================================
        # WATERFALL PLOT
        # ====================================================

        st.subheader(
            "📊 SHAP Waterfall Plot"
        )

        st.caption(
            """
            The waterfall plot shows how the applicant's
            individual features move the model prediction
            away from or toward its baseline.
            """
        )


        explanation = shap.Explanation(

            values=shap_values,

            base_values=shap_base_value,

            data=input_df.iloc[0].values,

            feature_names=[
                FEATURE_LABELS.get(
                    feature,
                    feature
                )
                for feature in input_df.columns
            ],
        )


        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        shap.plots.waterfall(
            explanation,
            show=False
        )

        st.pyplot(
            fig,
            clear_figure=True
        )

        plt.close(fig)


        # ====================================================
        # SHAP DATA TABLE
        # ====================================================

        with st.expander(
            "📋 View detailed feature contributions"
        ):

            st.dataframe(
                shap_df[
                    [
                        "Feature",
                        "Value",
                        "SHAP Value",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )


        # ====================================================
        # COUNTERFACTUAL SUGGESTIONS
        # ====================================================

        st.divider()

        st.header(
            "💡 What-if suggestions"
        )

        st.markdown(
            """
            These are controlled **what-if experiments**.

            The application changes one selected feature
            at a time and checks whether the trained model
            produces a higher positive-class probability.

            These suggestions do **not** guarantee approval
            and should not be interpreted as financial advice.
            """
        )


        suggestions = (
            generate_counterfactual_suggestions(
                model,
                input_df,
                probability
            )
        )


        if len(suggestions) == 0:

            st.info(
                """
                No tested change produced a higher
                model probability for this applicant.
                """
            )

        else:

            for suggestion in suggestions[:5]:

                improvement_percentage = (
                    suggestion["improvement"]
                    * 100
                )

                new_probability_percentage = (
                    suggestion["new_probability"]
                    * 100
                )

                current_probability_percentage = (
                    suggestion["current_probability"]
                    * 100
                )

                st.markdown(
                    f"""
                    ### 🔹 {suggestion['label']}

                    **Current model probability:**
                    {current_probability_percentage:.1f}%

                    **Suggested what-if value:**
                    `{suggestion['suggested_value']}`

                    **New model probability:**
                    {new_probability_percentage:.1f}%

                    **Potential model improvement:**
                    +{improvement_percentage:.1f} percentage points
                    """
                )

                st.divider()


        # ====================================================
        # TECHNICAL DETAILS
        # ====================================================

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
                "**SHAP baseline value:**",
                f"{float(shap_base_value):.4f}"
            )

            st.write(
                "**Number of input features:**",
                len(input_df.columns)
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
            structure or SHAP explanation does not match
            the saved production model.
            """
        )

        with st.expander(
            "View technical error"
        ):

            st.exception(e)