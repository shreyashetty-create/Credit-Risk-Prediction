import os

import joblib
import numpy as np
import pandas as pd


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
# BASE VALID APPLICANT
# ============================================================

BASE_APPLICANT = {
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
# HELPER — LOAD MODEL
# ============================================================

def load_model():

    assert os.path.exists(
        MODEL_PATH
    ), "Production model does not exist."

    return joblib.load(
        MODEL_PATH
    )


# ============================================================
# HELPER — CREATE INPUT
# ============================================================

def create_input(overrides=None):

    applicant = BASE_APPLICANT.copy()

    if overrides:
        applicant.update(overrides)

    return pd.DataFrame(
        [applicant],
        columns=FEATURE_ORDER
    )


# ============================================================
# HELPER — RUN PREDICTION
# ============================================================

def run_prediction(model, input_df):

    prediction = model.predict(
        input_df
    )[0]

    probability = model.predict_proba(
        input_df
    )[0][1]

    return prediction, probability


# ============================================================
# TEST 1 — MINIMUM AGE
# ============================================================

def test_minimum_age():

    model = load_model()

    input_df = create_input({
        "alter": 18
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 2 — MAXIMUM AGE
# ============================================================

def test_maximum_age():

    model = load_model()

    input_df = create_input({
        "alter": 75
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 3 — MINIMUM CREDIT AMOUNT
# ============================================================

def test_minimum_credit_amount():

    model = load_model()

    input_df = create_input({
        "hoehe": 250
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 4 — MAXIMUM CREDIT AMOUNT
# ============================================================

def test_maximum_credit_amount():

    model = load_model()

    input_df = create_input({
        "hoehe": 20000
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 5 — MINIMUM CREDIT DURATION
# ============================================================

def test_minimum_credit_duration():

    model = load_model()

    input_df = create_input({
        "laufzeit": 4
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 6 — MAXIMUM CREDIT DURATION
# ============================================================

def test_maximum_credit_duration():

    model = load_model()

    input_df = create_input({
        "laufzeit": 72
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 7 — LOWEST VALID CATEGORICAL VALUES
# ============================================================

def test_lowest_category_values():

    model = load_model()

    input_df = create_input({

        "laufkont": 1,
        "moral": 0,
        "verw": 0,
        "sparkont": 1,
        "beszeit": 1,
        "rate": 1,
        "famges": 1,
        "buerge": 1,
        "wohnzeit": 1,
        "verm": 1,
        "weitkred": 1,
        "wohn": 1,
        "bishkred": 1,
        "beruf": 1,
        "pers": 1,
        "telef": 1,
        "gastarb": 1,
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 8 — HIGHEST VALID CATEGORICAL VALUES
# ============================================================

def test_highest_category_values():

    model = load_model()

    input_df = create_input({

        "laufkont": 4,
        "moral": 5,
        "verw": 4,
        "sparkont": 5,
        "beszeit": 5,
        "rate": 4,
        "famges": 4,
        "buerge": 3,
        "wohnzeit": 4,
        "verm": 4,
        "weitkred": 3,
        "wohn": 3,
        "bishkred": 4,
        "beruf": 4,
        "pers": 2,
        "telef": 2,
        "gastarb": 2,
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 9 — EXTREME COMBINATION
# ============================================================

def test_extreme_combination():

    model = load_model()

    input_df = create_input({

        "laufkont": 1,
        "laufzeit": 72,
        "moral": 5,
        "verw": 4,
        "hoehe": 20000,
        "sparkont": 1,
        "beszeit": 1,
        "rate": 4,
        "famges": 1,
        "buerge": 1,
        "wohnzeit": 1,
        "verm": 4,
        "alter": 18,
        "weitkred": 3,
        "wohn": 1,
        "bishkred": 4,
        "beruf": 1,
        "pers": 1,
        "telef": 1,
        "gastarb": 2,
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 10 — EXTREME POSITIVE-SIDE COMBINATION
# ============================================================

def test_opposite_extreme_combination():

    model = load_model()

    input_df = create_input({

        "laufkont": 4,
        "laufzeit": 4,
        "moral": 2,
        "verw": 2,
        "hoehe": 250,
        "sparkont": 5,
        "beszeit": 5,
        "rate": 1,
        "famges": 4,
        "buerge": 3,
        "wohnzeit": 4,
        "verm": 1,
        "alter": 75,
        "weitkred": 1,
        "wohn": 2,
        "bishkred": 1,
        "beruf": 4,
        "pers": 1,
        "telef": 2,
        "gastarb": 1,
    })

    prediction, probability = run_prediction(
        model,
        input_df
    )

    assert prediction in [0, 1]

    assert 0.0 <= probability <= 1.0


# ============================================================
# TEST 11 — NO NaN AFTER EXTREME INPUT
# ============================================================

def test_extreme_input_contains_no_nan():

    input_df = create_input({

        "alter": 18,
        "hoehe": 20000,
        "laufzeit": 72
    })

    assert not input_df.isnull().values.any()


# ============================================================
# TEST 12 — INPUT SHAPE REMAINS VALID
# ============================================================

def test_extreme_input_shape():

    input_df = create_input({

        "alter": 18,
        "hoehe": 20000,
        "laufzeit": 72
    })

    assert input_df.shape == (1, 20)