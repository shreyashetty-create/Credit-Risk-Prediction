import os
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "credit_risk_model.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "german_credit_data.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "models",
    "explanations"
)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("Loading model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    return model


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    X = df.drop("kredit", axis=1)

    return X


# ============================================================
# IDENTIFY MODEL TYPE
# ============================================================

def identify_model(model):

    """
    Identify the actual sklearn model inside the pipeline.
    """

    if hasattr(model, "named_steps"):

        actual_model = model.named_steps.get(
            "model"
        )

    else:

        actual_model = model

    return actual_model


# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

def create_explainer(model, X):

    actual_model = identify_model(model)

    model_name = actual_model.__class__.__name__

    print(
        f"\nProduction model detected: {model_name}"
    )

    # --------------------------------------------------------
    # Tree-based models
    # --------------------------------------------------------

    if model_name in [
        "RandomForestClassifier",
        "GradientBoostingClassifier"
    ]:

        print(
            "Using SHAP TreeExplainer..."
        )

        # For pipelines, transform data if necessary
        if hasattr(model, "named_steps"):

            preprocessing_steps = []

            for name, step in model.named_steps.items():

                if name != "model":

                    preprocessing_steps.append(
                        step
                    )

            X_transformed = X.copy()

            for step in preprocessing_steps:

                X_transformed = step.transform(
                    X_transformed
                )

        else:

            X_transformed = X

        # Convert numpy array back to DataFrame
        if not isinstance(
            X_transformed,
            pd.DataFrame
        ):

            X_transformed = pd.DataFrame(
                X_transformed,
                columns=X.columns,
                index=X.index
            )

        explainer = shap.TreeExplainer(
            actual_model
        )

        return (
            explainer,
            X_transformed,
            X.columns,
            "tree"
        )

    # --------------------------------------------------------
    # Logistic Regression
    # --------------------------------------------------------

    elif model_name == "LogisticRegression":

        print(
            "Using SHAP LinearExplainer..."
        )

        # Transform data through pipeline
        if hasattr(model, "named_steps"):

            X_transformed = X.copy()

            for name, step in model.named_steps.items():

                if name != "model":

                    X_transformed = step.transform(
                        X_transformed
                    )

        else:

            X_transformed = X

        if not isinstance(
            X_transformed,
            pd.DataFrame
        ):

            X_transformed = pd.DataFrame(
                X_transformed,
                columns=X.columns,
                index=X.index
            )

        explainer = shap.LinearExplainer(
            actual_model,
            X_transformed
        )

        return (
            explainer,
            X_transformed,
            X.columns,
            "linear"
        )

    else:

        raise ValueError(
            f"Unsupported model type: {model_name}"
        )


# ============================================================
# GET SHAP VALUES
# ============================================================

def get_shap_values(
    explainer,
    X_transformed
):

    shap_values = explainer(
        X_transformed
    )

    return shap_values


# ============================================================
# SINGLE APPLICANT EXPLANATION
# ============================================================

def explain_applicant(
    model,
    X,
    shap_values,
    feature_names,
    applicant_index=0
):

    print(
        "\nExplaining first applicant..."
    )

    applicant = X.iloc[
        applicant_index
    ]

    # SHAP values for applicant
    values = shap_values.values[
        applicant_index
    ]

    # Handle binary classification shape
    if values.ndim > 1:

        values = values[:, 1]

    # Prediction
    prediction = model.predict(
        X.iloc[
            [applicant_index]
        ]
    )[0]

    probability = model.predict_proba(
        X.iloc[
            [applicant_index]
        ]
    )[0, 1]

    # Base value
    base_value = shap_values.base_values[
        applicant_index
    ]

    if np.ndim(base_value) > 0:

        base_value = np.asarray(
            base_value
        ).flatten()

        if len(base_value) > 1:

            base_value = base_value[1]

        else:

            base_value = base_value[0]

    print(
        f"\nPrediction: {prediction}"
    )

    print(
        f"Probability: {probability:.4f}"
    )

    print(
        f"Base value: {float(base_value):.4f}"
    )

    # Create contribution table
    explanation_df = pd.DataFrame({

        "Feature": feature_names,

        "Value": applicant.values,

        "SHAP Value": values

    })

    explanation_df[
        "Absolute SHAP"
    ] = explanation_df[
        "SHAP Value"
    ].abs()

    explanation_df = explanation_df.sort_values(
        "Absolute SHAP",
        ascending=False
    )

    print(
        "\nFeature Contributions:"
    )

    print(
        explanation_df[
            [
                "Feature",
                "Value",
                "SHAP Value"
            ]
        ].to_string(
            index=False
        )
    )

    return (
        explanation_df,
        shap_values,
        applicant_index
    )


# ============================================================
# GLOBAL FEATURE IMPORTANCE
# ============================================================

def calculate_global_importance(
    shap_values,
    feature_names
):

    print(
        "\nCalculating global feature importance..."
    )

    values = shap_values.values

    # Binary classification handling
    if values.ndim == 3:

        values = values[:, :, 1]

    mean_abs_shap = np.abs(
        values
    ).mean(
        axis=0
    )

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Mean Absolute SHAP":
            mean_abs_shap

    })

    importance_df = importance_df.sort_values(
        "Mean Absolute SHAP",
        ascending=False
    )

    print(
        importance_df.head(10).to_string(
            index=False
        )
    )

    return importance_df


# ============================================================
# WATERFALL PLOT
# ============================================================

def create_waterfall_plot(
    shap_values,
    applicant_index
):

    print("\nGenerating SHAP waterfall plot...")

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    explanation = shap_values[applicant_index]

    # --------------------------------------------------------
    # Handle binary classification
    # --------------------------------------------------------

    # If SHAP returned multiple outputs/classes,
    # select class 1 (credit risk = 1)
    if explanation.values.ndim == 2:

        explanation = shap.Explanation(
            values=explanation.values[:, 1],
            base_values=explanation.base_values[1],
            data=explanation.data,
            feature_names=explanation.feature_names
        )

    plt.figure()

    shap.plots.waterfall(
        explanation,
        show=False
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "applicant_waterfall.png"
    )

    plt.savefig(
        output_path,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Waterfall plot saved to:\n"
        f"{output_path}"
    )


# ============================================================
# GLOBAL SHAP PLOT
# ============================================================

def create_global_plot(
    shap_values,
    feature_names
):

    print(
        "\nGenerating global SHAP plot..."
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    values = shap_values.values

    if values.ndim == 3:

        values = values[:, :, 1]

    plt.figure()

    shap.summary_plot(
        values,
        features=shap_values.data,
        feature_names=feature_names,
        show=False
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "global_shap_importance.png"
    )

    plt.savefig(
        output_path,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Global SHAP plot saved to:\n"
        f"{output_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("CREDIT RISK - SHAP EXPLAINER")
    print("=" * 60)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    X = load_data()

    # --------------------------------------------------------
    # Create appropriate explainer automatically
    # --------------------------------------------------------

    (
        explainer,
        X_transformed,
        feature_names,
        explainer_type
    ) = create_explainer(
        model,
        X
    )

    # --------------------------------------------------------
    # Calculate SHAP values
    # --------------------------------------------------------

    print(
        "\nCalculating SHAP values..."
    )

    shap_values = get_shap_values(
        explainer,
        X_transformed
    )

    # --------------------------------------------------------
    # Applicant explanation
    # --------------------------------------------------------

    (
        explanation_df,
        shap_values,
        applicant_index
    ) = explain_applicant(
        model,
        X,
        shap_values,
        feature_names,
        applicant_index=0
    )

    # --------------------------------------------------------
    # Global importance
    # --------------------------------------------------------

    importance_df = calculate_global_importance(
        shap_values,
        feature_names
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    create_waterfall_plot(
        shap_values,
        applicant_index
    )

    create_global_plot(
        shap_values,
        feature_names
    )

    print(
        "\nSHAP explanation completed."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()