
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(filepath, processed_filepath):

    # =========================================
    # 1. LOAD RAW DATA
    # =========================================

    df = pd.read_csv(filepath)

    # Remove accidental index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # =========================================
    # 2. SEPARATE FEATURES AND TARGET
    # =========================================

    X = df.drop(columns=["kredit"])
    y = df["kredit"]

    # =========================================
    # 3. DEFINE FEATURE TYPES
    # =========================================

    numerical_features = [
        "laufzeit",
        "hoehe",
        "alter"
    ]

    categorical_features = [
        "laufkont",
        "moral",
        "verw",
        "sparkont",
        "beszeit",
        "rate",
        "famges",
        "buerge",
        "wohnzeit",
        "verm",
        "weitkred",
        "wohn",
        "bishkred",
        "beruf",
        "pers",
        "telef",
        "gastarb"
    ]

    # =========================================
    # 4. ONE-HOT ENCODE CATEGORICAL FEATURES
    # =========================================

    X = pd.get_dummies(
        X,
        columns=categorical_features,
        drop_first=True,
        dtype=int
    )

    # =========================================
    # 5. SAVE CLEANED + ENCODED DATASET
    # =========================================

    processed_df = X.copy()

    # Add target back
    processed_df["kredit"] = y.values

    # Create processed directory if it doesn't exist
    os.makedirs(
        os.path.dirname(processed_filepath),
        exist_ok=True
    )

    # Save processed dataset
    processed_df.to_csv(
        processed_filepath,
        index=False
    )

    print(f"Processed dataset saved to: {processed_filepath}")

    # =========================================
    # 6. TRAIN-TEST SPLIT
    # =========================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # =========================================
    # 7. SCALE NUMERICAL FEATURES
    # =========================================

    scaler = StandardScaler()

    # IMPORTANT:
    # fit_transform ONLY on training data
    X_train[numerical_features] = scaler.fit_transform(
        X_train[numerical_features]
    )

    # IMPORTANT:
    # Only transform test data
    X_test[numerical_features] = scaler.transform(
        X_test[numerical_features]
    )

    # =========================================
    # 8. CONVERT TO NUMPY
    # =========================================

    X_train = X_train.to_numpy(dtype=float)
    X_test = X_test.to_numpy(dtype=float)

    y_train = y_train.to_numpy()
    y_test = y_test.to_numpy()

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler
    )

if __name__ == "__main__":

    raw_path = "data/raw/german_credit_data.csv"

    processed_path = "data/processed/german_credit_processed.csv"

    preprocess_data(
        raw_path,
        processed_path
    )