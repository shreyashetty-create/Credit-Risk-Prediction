import os
import time
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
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
# 1. LOAD DATA
# ============================================================

def load_data(filepath):
    """
    Load the German Credit dataset.

    'kredit' is the target column.
    """

    df = pd.read_csv(filepath)

    X = df.drop("kredit", axis=1)
    y = df["kredit"]

    return X, y


# ============================================================
# 2. CREATE PREPROCESSING
# ============================================================

def create_preprocessor():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )
    ])


# ============================================================
# 3. CREATE MODELS
# ============================================================

def create_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42
        )
    }

    return models


# ============================================================
# 4. CREATE PIPELINE FOR A MODEL
# ============================================================

def create_pipeline(model):

    pipeline = Pipeline([
        (
            "preprocessing",
            create_preprocessor()
        ),

        (
            "model",
            model
        )
    ])

    return pipeline


# ============================================================
# 5. TRAIN MODELS
# ============================================================

def train_models(X_train, y_train):

    models = create_models()

    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = create_pipeline(model)

        start_time = time.time()

        pipeline.fit(
            X_train,
            y_train
        )

        training_time = time.time() - start_time

        print(
            f"{name} training time: "
            f"{training_time:.4f} seconds"
        )

        trained_models[name] = pipeline

    return trained_models


# ============================================================
# 6. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    # Predicted classes
    y_pred = model.predict(X_test)

    # Probability of class 1
    y_probability = model.predict_proba(X_test)[:, 1]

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

    matrix = confusion_matrix(
        y_test,
        y_pred
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": matrix
    }


# ============================================================
# 7. COMPARE MODELS
# ============================================================

def compare_models(
    trained_models,
    X_test,
    y_test
):

    results = {}

    print("\n")
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    for name, model in trained_models.items():

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        results[name] = metrics

        print(f"\n{name}")

        print(
            f"Accuracy  : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Precision : "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall    : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1 Score  : "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"ROC-AUC   : "
            f"{metrics['roc_auc']:.4f}"
        )

        print("Confusion Matrix:")
        print(metrics["confusion_matrix"])

    return results


# ============================================================
# 8. HYPERPARAMETER GRIDS
# ============================================================

def get_parameter_grids():

    parameter_grids = {

        "Logistic Regression": {

            "model__C": [
                0.01,
                0.1,
                1,
                10,
                100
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
                10,
                20
            ],

            "model__min_samples_split": [
                2,
                5,
                10
            ]
        },


        "Gradient Boosting": {

            "model__n_estimators": [
                100,
                200
            ],

            "model__learning_rate": [
                0.01,
                0.05,
                0.1
            ],

            "model__max_depth": [
                2,
                3,
                5
            ]
        }
    }

    return parameter_grids


# ============================================================
# 9. HYPERPARAMETER TUNING
# ============================================================

def tune_models(X_train, y_train):

    models = create_models()

    parameter_grids = get_parameter_grids()

    tuned_models = {}

    print("\n")
    print("=" * 70)
    print("HYPERPARAMETER TUNING")
    print("=" * 70)

    for name, model in models.items():

        print(f"\nTuning {name}...")

        pipeline = create_pipeline(model)

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grids[name],
            cv=5,
            scoring="roc_auc",
            n_jobs=-1
        )

        start_time = time.time()

        grid_search.fit(
            X_train,
            y_train
        )

        tuning_time = time.time() - start_time

        print(
            f"Best parameters: "
            f"{grid_search.best_params_}"
        )

        print(
            f"Best CV ROC-AUC: "
            f"{grid_search.best_score_:.4f}"
        )

        print(
            f"Tuning time: "
            f"{tuning_time:.2f} seconds"
        )

        tuned_models[name] = grid_search.best_estimator_

    return tuned_models


# ============================================================
# 10. SELECT BEST MODEL
# ============================================================

def select_best_model(
    tuned_models,
    X_test,
    y_test
):

    best_name = None
    best_score = -1
    best_model = None

    print("\n")
    print("=" * 70)
    print("TUNED MODEL COMPARISON")
    print("=" * 70)

    for name, model in tuned_models.items():

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        print(f"\n{name}")

        print(
            f"Accuracy  : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Precision : "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall    : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1 Score  : "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"ROC-AUC   : "
            f"{metrics['roc_auc']:.4f}"
        )

        if metrics["roc_auc"] > best_score:

            best_score = metrics["roc_auc"]
            best_name = name
            best_model = model

    print("\n")
    print("=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(f"Model: {best_name}")
    print(f"ROC-AUC: {best_score:.4f}")

    return best_name, best_model


# ============================================================
# 11. SAVE MODEL
# ============================================================

def save_model(model, filepath):

    directory = os.path.dirname(filepath)

    if directory:
        os.makedirs(
            directory,
            exist_ok=True
        )

    joblib.dump(
        model,
        filepath
    )

    print(
        f"\nModel saved to: {filepath}"
    )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # File paths
    # --------------------------------------------------------

    data_path = "data/raw/german_credit_data.csv"

    model_path = "models/credit_risk_model.pkl"


    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("=" * 70)
    print("CREDIT RISK PREDICTION")
    print("=" * 70)

    print("\nLoading dataset...")

    X, y = load_data(data_path)

    print(
        f"Dataset shape: {X.shape}"
    )

    print("\nTarget distribution:")

    print(
        y.value_counts()
    )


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
        f"\nTraining samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing samples: "
        f"{len(X_test)}"
    )


    # --------------------------------------------------------
    # Train production models
    # --------------------------------------------------------

    trained_models = train_models(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # Compare baseline models
    # --------------------------------------------------------

    baseline_results = compare_models(
        trained_models,
        X_test,
        y_test
    )


    # --------------------------------------------------------
    # Hyperparameter tuning
    # --------------------------------------------------------

    tuned_models = tune_models(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # Select best tuned model
    # --------------------------------------------------------

    best_name, best_model = select_best_model(
        tuned_models,
        X_test,
        y_test
    )


    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    save_model(
        best_model,
        model_path
    )


    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Final production model: {best_name}"
    )

    print(
        f"Saved to: {model_path}"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()