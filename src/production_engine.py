import os
import time
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "german_credit_data.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "credit_risk_model.pkl"
)

RESULTS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "model_comparison.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    print("\nTarget distribution:")
    print(df["kredit"].value_counts())

    X = df.drop("kredit", axis=1)
    y = df["kredit"]

    return X, y


# ============================================================
# CREATE MODELS
# ============================================================

def create_models():

    models = {

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            )
        ]),

        "Random Forest": Pipeline([
            (
                "model",
                RandomForestClassifier(
                    random_state=42
                )
            )
        ]),

        "Gradient Boosting": Pipeline([
            (
                "model",
                GradientBoostingClassifier(
                    random_state=42
                )
            )
        ])
    }

    return models


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_probability = model.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc,
        "Confusion Matrix": cm
    }


# ============================================================
# PRINT RESULTS
# ============================================================

def print_results(model_name, results):

    print(f"\n{model_name}")

    print(
        f"Accuracy  : {results['Accuracy']:.4f}"
    )

    print(
        f"Precision : {results['Precision']:.4f}"
    )

    print(
        f"Recall    : {results['Recall']:.4f}"
    )

    print(
        f"F1 Score  : {results['F1']:.4f}"
    )

    print(
        f"ROC-AUC   : {results['ROC-AUC']:.4f}"
    )

    print("Confusion Matrix:")

    print(results["Confusion Matrix"])


# ============================================================
# HYPERPARAMETER GRIDS
# ============================================================

def create_parameter_grids():

    parameter_grids = {

        "Logistic Regression": {

            "model__C": [
                0.01,
                0.1,
                1,
                10
            ],

            "model__solver": [
                "lbfgs",
                "liblinear"
            ]
        },

        "Random Forest": {

            "model__n_estimators": [
                100,
                200
            ],

            "model__max_depth": [
                None,
                5,
                10
            ],

            "model__min_samples_split": [
                2,
                5
            ]
        },

        "Gradient Boosting": {

            "model__n_estimators": [
                50,
                100
            ],

            "model__learning_rate": [
                0.05,
                0.1
            ],

            "model__max_depth": [
                2,
                3
            ]
        }
    }

    return parameter_grids


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREDIT RISK PREDICTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    X, y = load_data()

    # --------------------------------------------------------
    # Train/Test Split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(
        f"\nTraining samples: {len(X_train)}"
    )

    print(
        f"Testing samples: {len(X_test)}"
    )

    # --------------------------------------------------------
    # Create models
    # --------------------------------------------------------

    models = create_models()

    # --------------------------------------------------------
    # Baseline training
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("BASELINE MODEL TRAINING")
    print("=" * 70)

    baseline_results = {}

    for name, model in models.items():

        print(
            f"\nTraining {name}..."
        )

        start_time = time.time()

        model.fit(
            X_train,
            y_train
        )

        training_time = (
            time.time() - start_time
        )

        results = evaluate_model(
            model,
            X_test,
            y_test
        )

        results["Training Time"] = training_time

        baseline_results[name] = results

        print(
            f"{name} training time: "
            f"{training_time:.4f} seconds"
        )

        print_results(
            name,
            results
        )

    # --------------------------------------------------------
    # Hyperparameter tuning
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING")
    print("=" * 70)

    parameter_grids = create_parameter_grids()

    tuned_results = {}

    tuned_models = {}

    for name, model in models.items():

        print(
            f"\nTuning {name}..."
        )

        start_time = time.time()

        grid_search = GridSearchCV(
            estimator=model,
            param_grid=parameter_grids[name],
            scoring="roc_auc",
            cv=5,
            n_jobs=-1
        )

        grid_search.fit(
            X_train,
            y_train
        )

        tuning_time = (
            time.time() - start_time
        )

        best_model = grid_search.best_estimator_

        results = evaluate_model(
            best_model,
            X_test,
            y_test
        )

        results["Training Time"] = tuning_time

        results["Best Parameters"] = (
            grid_search.best_params_
        )

        results["CV ROC-AUC"] = (
            grid_search.best_score_
        )

        tuned_models[name] = best_model

        tuned_results[name] = results

        print(
            f"Best parameters: "
            f"{grid_search.best_params__ if False else grid_search.best_params_}"
        )

        print(
            f"Best CV ROC-AUC: "
            f"{grid_search.best_score_:.4f}"
        )

        print(
            f"Tuning time: "
            f"{tuning_time:.4f} seconds"
        )

        print_results(
            name,
            results
        )

    # --------------------------------------------------------
    # DYNAMIC MODEL SELECTION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DYNAMIC MODEL SELECTION")
    print("=" * 70)

    # Select the model with highest TEST ROC-AUC
    best_model_name = max(
        tuned_results,
        key=lambda name:
        tuned_results[name]["ROC-AUC"]
    )

    best_model = tuned_models[
        best_model_name
    ]

    best_roc_auc = tuned_results[
        best_model_name
    ]["ROC-AUC"]

    print(
        "\nBest production model:"
    )

    print(
        f"{best_model_name}"
    )

    print(
        f"ROC-AUC: {best_roc_auc:.4f}"
    )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    os.makedirs(
        os.path.dirname(MODEL_PATH),
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    print(
        f"\nModel saved to:"
        f"\n{MODEL_PATH}"
    )

    # --------------------------------------------------------
    # Create comparison table
    # --------------------------------------------------------

    comparison_rows = []

    for name, results in tuned_results.items():

        comparison_rows.append({

            "Model": name,

            "Accuracy":
                results["Accuracy"],

            "Precision":
                results["Precision"],

            "Recall":
                results["Recall"],

            "F1":
                results["F1"],

            "ROC-AUC":
                results["ROC-AUC"],

            "CV ROC-AUC":
                results["CV ROC-AUC"],

            "Training Time":
                results["Training Time"],

            "Best Parameters":
                str(
                    results["Best Parameters"]
                )
        })

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    # Sort by ROC-AUC
    comparison_df = comparison_df.sort_values(
        "ROC-AUC",
        ascending=False
    )

    # Save results
    os.makedirs(
        os.path.dirname(RESULTS_PATH),
        exist_ok=True
    )

    comparison_df.to_csv(
        RESULTS_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Display final comparison
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        comparison_df[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
                "CV ROC-AUC"
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nComparison saved to:"
        f"\n{RESULTS_PATH}"
    )

    print(
        "\nFinal production model:"
        f" {best_model_name}"
    )

    print(
        f"Final ROC-AUC: {best_roc_auc:.4f}"
    )

    print("\n" + "=" * 70)
    print("PRODUCTION PIPELINE COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()