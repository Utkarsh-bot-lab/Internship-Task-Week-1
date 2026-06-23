"""Titanic preprocessing and feature engineering pipeline.

This script keeps the original titanic.csv unchanged, creates EDA plots,
handles missing values, engineers features, performs a leakage-safe
train/test split and scaling workflow, and exports all assignment outputs.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("titanic.csv")
FIGURES_DIR = Path("reports") / "figures"
MPL_CONFIG_DIR = Path(".matplotlib")
TARGET_COLUMN = "Survived"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Keep Matplotlib cache/config inside the project so the script can run in
# restricted environments where the user home directory is not writable.
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_histogram(df: pd.DataFrame, column: str, title: str, filename: str) -> None:
    """Save a histogram for a column when the column exists."""
    if column not in df.columns:
        print(f"Skipped histogram for {column}: column not found.")
        return

    plt.figure(figsize=(8, 5))
    plt.hist(df[column].dropna(), bins=10, edgecolor="black", color="#4C78A8")
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close()


def save_boxplot(df: pd.DataFrame, column: str, title: str, filename: str) -> None:
    """Save a boxplot for a column when the column exists."""
    if column not in df.columns:
        print(f"Skipped boxplot for {column}: column not found.")
        return

    plt.figure(figsize=(8, 5))
    plt.boxplot(df[column].dropna(), orientation="horizontal", patch_artist=True)
    plt.title(title)
    plt.xlabel(column)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data and run required EDA checks.
    # ------------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)
    print("\n--- df.head() ---")
    print(df.head())
    print("\n--- df.info() ---")
    df.info()
    print("\n--- df.describe() ---")
    print(df.describe(include="all"))
    print("\n--- df.isnull().sum() ---")
    print(df.isnull().sum())

    # Plot distributions and outliers before preprocessing so the original
    # data shape is visible before imputation, encoding, and scaling.
    save_histogram(df, "Age", "Age Distribution Before Preprocessing", "age_before_histogram.png")
    save_histogram(df, "Fare", "Fare Distribution Before Preprocessing", "fare_before_histogram.png")
    save_boxplot(df, "Age", "Age Outliers Before Preprocessing", "age_before_boxplot.png")
    save_boxplot(df, "Fare", "Fare Outliers Before Preprocessing", "fare_before_boxplot.png")

    processed_df = df.copy()

    # ------------------------------------------------------------------
    # 2. Missing value handling.
    # Numerical columns use median imputation because the median is robust
    # to outliers. Categorical columns use mode imputation because the mode
    # preserves the most common observed category.
    # ------------------------------------------------------------------
    numeric_columns = processed_df.select_dtypes(include="number").columns.tolist()
    categorical_columns = processed_df.select_dtypes(exclude="number").columns.tolist()

    imputed_numeric = [
        column for column in numeric_columns if processed_df[column].isnull().sum() > 0
    ]
    imputed_categorical = [
        column for column in categorical_columns if processed_df[column].isnull().sum() > 0
    ]

    for column in numeric_columns:
        processed_df[column] = processed_df[column].fillna(processed_df[column].median())

    for column in categorical_columns:
        if not processed_df[column].mode(dropna=True).empty:
            processed_df[column] = processed_df[column].fillna(
                processed_df[column].mode(dropna=True)[0]
            )

    print("\nNumerical columns imputed with median:", imputed_numeric or "None")
    print("Categorical columns imputed with mode:", imputed_categorical or "None")

    # ------------------------------------------------------------------
    # 3. Categorical encoding.
    # Sex is binary encoded as required. Embarked is one-hot encoded so the
    # model receives numeric indicator columns instead of raw text labels.
    # The current titanic.csv does not contain Sex or Embarked, so these
    # steps run only when those columns are present.
    # ------------------------------------------------------------------
    if "Sex" in processed_df.columns:
        processed_df["Sex"] = (
            processed_df["Sex"].str.lower().map({"male": 0, "female": 1}).astype(int)
        )
    else:
        print("Sex column not found; binary encoding skipped for this dataset.")

    if "Embarked" in processed_df.columns:
        processed_df = pd.get_dummies(processed_df, columns=["Embarked"], prefix="Embarked")
    else:
        print("Embarked column not found; one-hot encoding skipped for this dataset.")

    # ------------------------------------------------------------------
    # 4. Feature engineering.
    # Fare_Per_Age captures how much fare was paid relative to passenger age.
    # Adding 1 avoids division by zero for infants or records with age 0.
    # ------------------------------------------------------------------
    if {"Fare", "Age"}.issubset(processed_df.columns):
        processed_df["Fare_Per_Age"] = processed_df["Fare"] / (processed_df["Age"] + 1)

    if processed_df.isnull().sum().sum() != 0:
        raise ValueError("Missing values remain after preprocessing.")

    # Convert any boolean one-hot columns to integers and verify all model
    # inputs are numeric before scaling.
    bool_columns = processed_df.select_dtypes(include="bool").columns
    processed_df[bool_columns] = processed_df[bool_columns].astype(int)

    # PassengerId is an identifier, not a predictive model feature.
    feature_columns = [
        column
        for column in processed_df.columns
        if column not in {TARGET_COLUMN, "PassengerId"}
    ]
    X = processed_df[feature_columns].copy()
    y = processed_df[TARGET_COLUMN].copy()

    non_numeric_features = X.select_dtypes(exclude="number").columns.tolist()
    if non_numeric_features:
        raise TypeError(f"Non-numeric model features remain: {non_numeric_features}")

    # ------------------------------------------------------------------
    # 5-7. Train/test split and leakage-safe scaling.
    # The split happens before scaling. The StandardScaler is fit only on
    # X_train, then reused to transform X_test. This prevents information
    # from the test set from influencing training-time preprocessing.
    # Encoded categorical columns stay unchanged; only continuous numerical
    # columns are standardized.
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    numerical_scale_columns = [
        column for column in ["Age", "Fare", "Fare_Per_Age"] if column in X_train.columns
    ]

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    if numerical_scale_columns:
        X_train_scaled[numerical_scale_columns] = scaler.fit_transform(
            X_train[numerical_scale_columns]
        )
        X_test_scaled[numerical_scale_columns] = scaler.transform(
            X_test[numerical_scale_columns]
        )

    # Use the fitted training scaler to show the fully transformed feature
    # space for post-scaling visual checks without fitting on the full data.
    X_all_scaled = X.copy()
    if numerical_scale_columns:
        X_all_scaled[numerical_scale_columns] = scaler.transform(X[numerical_scale_columns])

    save_histogram(
        X_all_scaled, "Age", "Age Distribution After Standard Scaling", "age_after_scaling_histogram.png"
    )
    save_histogram(
        X_all_scaled, "Fare", "Fare Distribution After Standard Scaling", "fare_after_scaling_histogram.png"
    )
    save_boxplot(
        X_all_scaled, "Age", "Age Outliers After Standard Scaling", "age_after_scaling_boxplot.png"
    )
    save_boxplot(
        X_all_scaled, "Fare", "Fare Outliers After Standard Scaling", "fare_after_scaling_boxplot.png"
    )

    # ------------------------------------------------------------------
    # 8-9. Export processed data and train/test splits.
    # ------------------------------------------------------------------
    processed_export = X_all_scaled.copy()
    processed_export[TARGET_COLUMN] = y.values
    processed_export.to_csv("processed_dataset.csv", index=False)
    X_train_scaled.to_csv("X_train.csv", index=False)
    X_test_scaled.to_csv("X_test.csv", index=False)
    y_train.to_csv("y_train.csv", index=False)
    y_test.to_csv("y_test.csv", index=False)

    print("\nFinal processed dataset missing values:")
    print(processed_export.isnull().sum())
    print("\nSaved processed_dataset.csv, X_train.csv, X_test.csv, y_train.csv, y_test.csv")
    print(f"Saved visualizations to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
