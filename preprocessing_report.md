# Titanic Data Preprocessing Report

## Dataset Overview

The project uses `titanic.csv` as the source dataset. The provided file contains passenger-level columns including `PassengerId`, `Survived`, `Pclass`, `Age`, and `Fare`.

`Survived` is the target variable. The model feature matrix `X` is created from the cleaned feature columns, while `y` is created from `Survived`. `PassengerId` is excluded from model features because it is an identifier rather than a meaningful predictor.

## EDA Findings

The notebook and script display:

- `df.head()` to inspect the first records.
- `df.info()` to inspect column types and non-null counts.
- `df.describe()` to summarize numeric distributions.
- `df.isnull().sum()` to identify missing values.

The generated before-preprocessing plots show the distributions and potential outliers for `Age` and `Fare`:

- `reports/figures/age_before_histogram.png`
- `reports/figures/fare_before_histogram.png`
- `reports/figures/age_before_boxplot.png`
- `reports/figures/fare_before_boxplot.png`

`Fare` typically has a wider spread than `Age`, so the boxplot is useful for checking fare outliers before scaling.

## Missing Value Handling Decisions

Numerical columns are imputed with the median. Median imputation is used because it is less sensitive to outliers than mean imputation.

Categorical columns are imputed with the mode. Mode imputation is appropriate for categorical values because it fills missing entries with the most frequent observed category.

The current source file does not contain missing values, but the pipeline still applies these rules so it remains correct if missing values are added later. The final exported dataset is checked to ensure no missing values remain.

## Encoding Decisions

The pipeline implements the assignment encoding rules:

- `Sex`: binary mapping where `male -> 0` and `female -> 1`.
- `Embarked`: one-hot encoding with separate indicator columns.

The provided `titanic.csv` does not include `Sex` or `Embarked`, so those steps are skipped for this specific file and documented in the script output. If those columns are present in a fuller Titanic dataset, the same script will encode them automatically.

All model features are validated to be numeric before scaling.

## Feature Engineering Decisions

The feature `Fare_Per_Age = Fare / (Age + 1)` is created. This feature measures fare paid relative to passenger age and can help represent differences in fare burden across age groups.

Adding `1` to `Age` prevents division by zero for infants or records where age could be zero.

## Scaling Results

`StandardScaler` is used for feature scaling. It standardizes selected continuous numerical columns so they have values centered around the training-set mean and scaled by the training-set standard deviation.

Only continuous numerical columns are scaled:

- `Age`
- `Fare`
- `Fare_Per_Age`

Encoded categorical columns, such as binary `Sex` or one-hot `Embarked` columns when present, are kept unchanged.

The after-scaling plots are saved as:

- `reports/figures/age_after_scaling_histogram.png`
- `reports/figures/fare_after_scaling_histogram.png`
- `reports/figures/age_after_scaling_boxplot.png`
- `reports/figures/fare_after_scaling_boxplot.png`

## Data Leakage Prevention

The data is split into training and testing sets before scaling:

- Training set: 80%
- Testing set: 20%
- `random_state=42`

The scaler is fit only on `X_train`. The already fitted scaler is then used to transform `X_test`. This prevents statistics from the test set, such as mean and standard deviation, from influencing the training preprocessing steps.

## Impact on Machine Learning Performance

The preprocessing pipeline improves model readiness by:

- Removing missing values that could break model training.
- Converting categorical values into numeric features.
- Creating `Fare_Per_Age`, which may add useful signal beyond raw `Fare` and `Age`.
- Scaling continuous features so distance-based and gradient-based algorithms are not dominated by larger numeric ranges.
- Preventing data leakage, which makes evaluation on the test set more reliable.

## Conclusion

The updated pipeline prepares the Titanic dataset for machine learning while preserving the original `titanic.csv`. It performs required EDA, handles missing values, applies encoding when the required columns are available, engineers `Fare_Per_Age`, performs a leakage-safe train/test split, scales only continuous numerical features, saves visualizations, and exports the processed dataset and split files.
