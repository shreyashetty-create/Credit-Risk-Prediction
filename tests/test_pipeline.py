import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest


# ============================================================
# PROJECT PATH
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
# EXPECTED FEATURES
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
# TEST APPLICANT
# ============================================================

TEST_APPLICANT = {
    "laufkont": 1,
    "laufzeit": 18,
    "moral": 4,
    "verw": 2,
    "hoehe": 2500,
    "sparkont": 1,
    "beszeit": 3,
    "rate": 2,
    "famges": 3,
    "buerge": 1,
    "wohnzeit": 2,
    "verm": 2,
    "alter": 30,
    "weitkred": 1,
    "wohn": 2,
    "bishkred": 2,
    "beruf": 3,
    "pers": 1,
    "telef": 2,
    "gastarb": 1,
}


# ============================================================
# FIXTURE — LOAD MODEL ONCE
# ============================================================

@pytest.fixture(scope="module")
def model():

    assert os.path.exists(
        MODEL_PATH
    ), (
        f"Production model not found at: "
        f"{MODEL_PATH}"
    )

    loaded_model = joblib.load(
        MODEL_PATH
    )

    return loaded_model


# ============================================================
# FIXTURE — CREATE INPUT DATAFRAME
# ============================================================

@pytest.fixture
def input_df():

    df = pd.DataFrame(
        [TEST_APPLICANT],
        columns=FEATURE_ORDER
    )

    return df


# ============================================================
# TEST 1 — MODEL FILE EXISTS
# ============================================================

def test_model_file_exists():

    assert os.path.exists(
        MODEL_PATH
    ), "Production model file does not exist."


# ============================================================
# TEST 2 — MODEL CAN BE LOADED
# ============================================================

def test_model_loads(model):

    assert model is not None


# ============================================================
# TEST 3 — FEATURE COUNT
# ============================================================

def test_feature_count():

    assert len(FEATURE_ORDER) == 20


# ============================================================
# TEST 4 — FEATURE NAMES ARE UNIQUE
# ============================================================

def test_feature_names_are_unique():

    assert len(FEATURE_ORDER) == len(
        set(FEATURE_ORDER)
    ), "Duplicate feature names detected."


# ============================================================
# TEST 5 — INPUT HAS CORRECT NUMBER OF FEATURES
# ============================================================

def test_input_feature_count(input_df):

    assert input_df.shape[1] == 20


# ============================================================
# TEST 6 — INPUT FEATURE ORDER
# ============================================================

def test_input_feature_order(input_df):

    assert list(
        input_df.columns
    ) == FEATURE_ORDER


# ============================================================
# TEST 7 — NO MISSING VALUES
# ============================================================

def test_input_has_no_missing_values(input_df):

    assert not input_df.isnull().values.any(), (
        "Input contains missing values."
    )


# ============================================================
# TEST 8 — ALL FEATURES ARE NUMERIC
# ============================================================

def test_input_features_are_numeric(input_df):

    assert all(
        pd.api.types.is_numeric_dtype(
            input_df[column]
        )
        for column in input_df.columns
    )


# ============================================================
# TEST 9 — MODEL ACCEPTS INPUT
# ============================================================

def test_model_accepts_input(
    model,
    input_df
):

    prediction = model.predict(
        input_df
    )

    assert prediction is not None


# ============================================================
# TEST 10 — PREDICTION IS BINARY
# ============================================================

def test_prediction_is_binary(
    model,
    input_df
):

    prediction = model.predict(
        input_df
    )[0]

    assert prediction in [0, 1]


# ============================================================
# TEST 11 — PREDICTION OUTPUT SHAPE
# ============================================================

def test_prediction_output_shape(
    model,
    input_df
):

    prediction = model.predict(
        input_df
    )

    assert prediction.shape == (1,)


# ============================================================
# TEST 12 — PROBABILITY CAN BE GENERATED
# ============================================================

def test_probability_output(
    model,
    input_df
):

    probability = model.predict_proba(
        input_df
    )

    assert probability is not None


# ============================================================
# TEST 13 — PROBABILITY SHAPE
# ============================================================

def test_probability_shape(
    model,
    input_df
):

    probability = model.predict_proba(
        input_df
    )

    assert probability.shape == (1, 2)


# ============================================================
# TEST 14 — PROBABILITY RANGE
# ============================================================

def test_probability_range(
    model,
    input_df
):

    probability = model.predict_proba(
        input_df
    )[0][1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 15 — PROBABILITIES SUM TO ONE
# ============================================================

def test_probabilities_sum_to_one(
    model,
    input_df
):

    probabilities = model.predict_proba(
        input_df
    )[0]

    assert np.isclose(
        probabilities.sum(),
        1.0
    )


# ============================================================
# TEST 16 — MODEL FEATURE COMPATIBILITY
# ============================================================

def test_model_feature_compatibility(
    model,
    input_df
):

    if hasattr(
        model,
        "feature_names_in_"
    ):

        expected_features = list(
            model.feature_names_in_
        )

        assert expected_features == FEATURE_ORDER


# ============================================================
# TEST 17 — MODEL HAS PREDICTION METHODS
# ============================================================

def test_model_has_required_methods(model):

    assert hasattr(
        model,
        "predict"
    )

    assert hasattr(
        model,
        "predict_proba"
    )


# ============================================================
# TEST 18 — COMPLETE PREDICTION PIPELINE
# ============================================================

def test_complete_prediction_pipeline(
    model,
    input_df
):

    prediction = model.predict(
        input_df
    )[0]

    probability = model.predict_proba(
        input_df
    )[0][1]

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0

    assert isinstance(
        probability,
        (float, np.floating)
    )