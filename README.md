# Titanic Preprocessing Project

## Project Overview

This project preprocesses the Titanic dataset for machine learning. It performs exploratory data analysis, missing value handling, categorical encoding, feature engineering, leakage-safe train/test splitting, feature scaling, visualization export, and processed data export.

The original `titanic.csv` is not modified.

## Dataset Description

The dataset file is `titanic.csv`. The provided version contains:

- `PassengerId`: passenger identifier.
- `Survived`: target variable where 0 means did not survive and 1 means survived.
- `Pclass`: passenger class.
- `Age`: passenger age.
- `Fare`: ticket fare.

The preprocessing code also supports fuller Titanic files containing `Sex` and `Embarked`.

## Folder Structure

```text
.
├── titanic.csv
├── feature_engineering.py
├── feature_engineering.ipynb
├── preprocessing_report.md
├── README.md
├── processed_dataset.csv
├── X_train.csv
├── X_test.csv
├── y_train.csv
├── y_test.csv
└── reports/
    └── figures/
        ├── age_before_histogram.png
        ├── fare_before_histogram.png
        ├── age_before_boxplot.png
        ├── fare_before_boxplot.png
        ├── age_after_scaling_histogram.png
        ├── fare_after_scaling_histogram.png
        ├── age_after_scaling_boxplot.png
        └── fare_after_scaling_boxplot.png
```

## Technologies Used

- Python
- pandas
- matplotlib
- scikit-learn
- Jupyter Notebook

## Preprocessing Workflow

1. Load `titanic.csv`.
2. Display EDA outputs: `df.head()`, `df.info()`, `df.describe()`, and `df.isnull().sum()`.
3. Save histograms and boxplots for `Age` and `Fare` before preprocessing.
4. Impute numerical columns with the median.
5. Impute categorical columns with the mode.
6. Encode categorical features.
7. Create `Fare_Per_Age`.
8. Create `X` and `y`, where `y = Survived`.
9. Split data into 80% training and 20% testing with `random_state=42`.
10. Fit `StandardScaler` only on `X_train`.
11. Transform `X_train` and `X_test`.
12. Save processed data and visualizations.

## Feature Engineering

The feature `Fare_Per_Age = Fare / (Age + 1)` is created to capture fare paid relative to passenger age. The `+ 1` prevents division by zero.

## Scaling Strategy

The project uses `StandardScaler`. The scaler is fit only on the training data to prevent data leakage. Only continuous numerical columns are scaled:

- `Age`
- `Fare`
- `Fare_Per_Age`

Encoded categorical features are kept unchanged.

## How to Run

Install dependencies:

```bash
python3 -m pip install pandas matplotlib scikit-learn notebook
```

Run the preprocessing script:

```bash
python3 feature_engineering.py
```

Or open and run:

```bash
jupyter notebook feature_engineering.ipynb
```

## Outputs Generated

- `processed_dataset.csv`
- `X_train.csv`
- `X_test.csv`
- `y_train.csv`
- `y_test.csv`
- Before-preprocessing plots in `reports/figures/`
- After-scaling plots in `reports/figures/`
