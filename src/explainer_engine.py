import os
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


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

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"Production model not found:\n{MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if "kredit" in df.columns:

        X = df.drop(
            "kredit",
            axis=1
        )

    else:

        X = df.copy()

    return X


# ============================================================
# IDENTIFY ACTUAL MODEL
# ============================================================

def identify_model(model):

    """
    If the saved object is a Pipeline,
    retrieve the actual ML model from it.
    """

    if hasattr(model, "named_steps"):

        if "model" in model.named_steps:

            return model.named_steps["model"]

    return model


# ============================================================
# TRANSFORM DATA FOR SHAP
# ============================================================

def transform_for_shap(
    model,
    X
):

    """
    Apply preprocessing steps from the saved
    sklearn Pipeline before sending data to SHAP.
    """

    X_transformed = X.copy()

    if hasattr(model, "named_steps"):

        for name, step in model.named_steps.items():

            if name == "model":
                break

            X_transformed = step.transform(
                X_transformed
            )

    if not isinstance(
        X_transformed,
        pd.DataFrame
    ):

        X_transformed = pd.DataFrame(
            X_transformed,
            columns=X.columns,
            index=X.index
        )

    return X_transformed


# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

def create_explainer(
    model,
    X_background
):

    actual_model = identify_model(
        model
    )

    model_name = (
        actual_model.__class__.__name__
    )

    X_transformed = transform_for_shap(
        model,
        X_background
    )

    # --------------------------------------------------------
    # RANDOM FOREST / GRADIENT BOOSTING
    # --------------------------------------------------------

    if model_name in [
        "RandomForestClassifier",
        "GradientBoostingClassifier"
    ]:

        explainer = shap.TreeExplainer(
            actual_model
        )

        return (
            explainer,
            X_transformed,
            model_name
        )

    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    elif model_name == "LogisticRegression":

        explainer = shap.LinearExplainer(
            actual_model,
            X_transformed
        )

        return (
            explainer,
            X_transformed,
            model_name
        )

    else:

        raise ValueError(
            f"Unsupported production model: {model_name}"
        )


# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

def get_shap_values(
    explainer,
    X_transformed
):

    """
    Return SHAP Explanation object.
    """

    return explainer(
        X_transformed
    )


# ============================================================
# NORMALIZE BINARY CLASS EXPLANATION
# ============================================================

def get_class_1_explanation(
    shap_explanation,
    row_index=0
):

    """
    Extract a single applicant explanation
    for class 1.

    This handles SHAP's different output formats.
    """

    explanation = shap_explanation[
        row_index
    ]

    values = np.asarray(
        explanation.values
    )

    base_values = np.asarray(
        explanation.base_values
    )

    # --------------------------------------------------------
    # Case 1:
    # values shape = (features,)
    # --------------------------------------------------------

    if values.ndim == 1:

        class_values = values

        if base_values.ndim == 0:

            class_base = float(
                base_values
            )

        elif base_values.size == 1:

            class_base = float(
                base_values.flatten()[0]
            )

        else:

            class_base = float(
                base_values.flatten()[1]
            )

    # --------------------------------------------------------
    # Case 2:
    # values shape = (features, classes)
    # --------------------------------------------------------

    elif values.ndim == 2:

        class_values = values[:, 1]

        if base_values.ndim == 0:

            class_base = float(
                base_values
            )

        elif base_values.ndim == 1:

            class_base = float(
                base_values[1]
            )

        else:

            class_base = float(
                base_values.reshape(
                    -1
                )[1]
            )

    else:

        raise ValueError(
            f"Unexpected SHAP value shape: {values.shape}"
        )

    return (
        class_values,
        class_base
    )


# ============================================================
# EXPLAIN SINGLE APPLICANT
# ============================================================

def explain_applicant(
    model,
    input_df,
    background_df=None
):

    """
    Generate a SHAP explanation for the applicant
    contained in input_df.

    input_df must contain exactly one applicant.
    """

    if len(input_df) != 1:

        raise ValueError(
            "input_df must contain exactly one applicant."
        )

    # --------------------------------------------------------
    # Background data
    # --------------------------------------------------------

    if background_df is None:

        background_df = load_data()

    # --------------------------------------------------------
    # Create explainer
    # --------------------------------------------------------

    (
        explainer,
        X_background_transformed,
        model_name
    ) = create_explainer(
        model,
        background_df
    )

    # --------------------------------------------------------
    # Transform applicant
    # --------------------------------------------------------

    X_applicant_transformed = transform_for_shap(
        model,
        input_df
    )

    # --------------------------------------------------------
    # Calculate SHAP
    # --------------------------------------------------------

    shap_explanation = explainer(
        X_applicant_transformed
    )

    # --------------------------------------------------------
    # Extract class 1
    # --------------------------------------------------------

    shap_values, base_value = (
        get_class_1_explanation(
            shap_explanation,
            row_index=0
        )
    )

    # --------------------------------------------------------
    # Feature names
    # --------------------------------------------------------

    feature_names = list(
        input_df.columns
    )

    # --------------------------------------------------------
    # Original applicant values
    # --------------------------------------------------------

    applicant_values = (
        input_df.iloc[0].values
    )

    # --------------------------------------------------------
    # Create contribution table
    # --------------------------------------------------------

    explanation_df = pd.DataFrame({

        "Feature":
            feature_names,

        "Value":
            applicant_values,

        "SHAP Value":
            shap_values

    })

    explanation_df[
        "Absolute SHAP"
    ] = explanation_df[
        "SHAP Value"
    ].abs()

    explanation_df = (
        explanation_df
        .sort_values(
            "Absolute SHAP",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = model.predict(
        input_df
    )[0]

    probability = model.predict_proba(
        input_df
    )[0, 1]

    return {
        "model_name": model_name,
        "prediction": int(prediction),
        "probability": float(probability),
        "base_value": float(base_value),
        "explanation_df": explanation_df,
        "shap_explanation": shap_explanation,
        "shap_values": shap_values,
    }


# ============================================================
# CREATE WATERFALL PLOT
# ============================================================

def create_waterfall_plot(
    explanation_result,
    show=False
):

    """
    Create a local SHAP waterfall plot for
    the current applicant.
    """

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    shap_values = explanation_result[
        "shap_values"
    ]

    base_value = explanation_result[
        "base_value"
    ]

    explanation_df = explanation_result[
        "explanation_df"
    ]

    feature_names = explanation_df[
        "Feature"
    ].tolist()

    feature_values = explanation_df[
        "Value"
    ].tolist()

    # --------------------------------------------------------
    # Create single-class Explanation object
    # --------------------------------------------------------

    explanation = shap.Explanation(

        values=shap_values,

        base_values=base_value,

        data=np.asarray(
            feature_values
        ),

        feature_names=feature_names

    )

    # --------------------------------------------------------
    # Create plot
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 7)
    )

    shap.plots.waterfall(
        explanation,
        show=False
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "applicant_waterfall.png"
    )

    plt.savefig(
        output_path,
        bbox_inches="tight",
        dpi=150
    )

    if show:

        plt.show()

    plt.close()

    return output_path


# ============================================================
# GLOBAL FEATURE IMPORTANCE
# ============================================================

def calculate_global_importance(
    model,
    X=None
):

    """
    Calculate mean absolute SHAP importance
    across the complete dataset.
    """

    if X is None:

        X = load_data()

    (
        explainer,
        X_transformed,
        model_name
    ) = create_explainer(
        model,
        X
    )

    shap_values = explainer(
        X_transformed
    )

    values = np.asarray(
        shap_values.values
    )

    # --------------------------------------------------------
    # Binary classification
    # --------------------------------------------------------

    if values.ndim == 3:

        values = values[
            :,
            :,
            1
        ]

    mean_abs_shap = np.abs(
        values
    ).mean(
        axis=0
    )

    importance_df = pd.DataFrame({

        "Feature":
            X.columns,

        "Mean Absolute SHAP":
            mean_abs_shap

    })

    importance_df = (
        importance_df
        .sort_values(
            "Mean Absolute SHAP",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return importance_df


# ============================================================
# CREATE GLOBAL SHAP PLOT
# ============================================================

def create_global_plot(
    model,
    X=None,
    show=False
):

    """
    Generate global SHAP feature importance plot.
    """

    if X is None:

        X = load_data()

    (
        explainer,
        X_transformed,
        model_name
    ) = create_explainer(
        model,
        X
    )

    shap_values = explainer(
        X_transformed
    )

    values = np.asarray(
        shap_values.values
    )

    if values.ndim == 3:

        values = values[
            :,
            :,
            1
        ]

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    plt.figure(
        figsize=(10, 7)
    )

    shap.summary_plot(
        values,
        features=X_transformed,
        feature_names=X.columns,
        show=False
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "global_shap_importance.png"
    )

    plt.savefig(
        output_path,
        bbox_inches="tight",
        dpi=150
    )

    if show:

        plt.show()

    plt.close()

    return output_path


# ============================================================
# ORIGINAL CLI WORKFLOW
# ============================================================

def main():

    print("=" * 60)
    print("CREDIT RISK - SHAP EXPLAINER")
    print("=" * 60)

    model = load_model()

    X = load_data()

    print(
        f"\nProduction model detected: "
        f"{identify_model(model).__class__.__name__}"
    )

    print(
        "\nExplaining first applicant..."
    )

    result = explain_applicant(
        model,
        X.iloc[[0]],
        background_df=X
    )

    print(
        f"\nPrediction: "
        f"{result['prediction']}"
    )

    print(
        f"Probability: "
        f"{result['probability']:.4f}"
    )

    print(
        f"Base value: "
        f"{result['base_value']:.4f}"
    )

    print(
        "\nFeature Contributions:"
    )

    print(
        result[
            "explanation_df"
        ][
            [
                "Feature",
                "Value",
                "SHAP Value"
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nCalculating global feature importance..."
    )

    importance_df = calculate_global_importance(
        model,
        X
    )

    print(
        importance_df.head(
            10
        ).to_string(
            index=False
        )
    )

    print(
        "\nGenerating SHAP waterfall plot..."
    )

    waterfall_path = create_waterfall_plot(
        result
    )

    print(
        f"Waterfall plot saved to:\n"
        f"{waterfall_path}"
    )

    print(
        "\nGenerating global SHAP plot..."
    )

    global_path = create_global_plot(
        model,
        X
    )

    print(
        f"Global SHAP plot saved to:\n"
        f"{global_path}"
    )

    print(
        "\nSHAP explanation completed."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()