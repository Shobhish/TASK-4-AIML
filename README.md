# Task 4: Classification with Logistic Regression

## Overview

This project builds a binary classifier using Logistic Regression to predict whether a breast tumor is malignant or benign. The model is trained on the Breast Cancer Wisconsin dataset and evaluated using a confusion matrix, precision, recall, F1-score, and ROC-AUC.

## Objective

- Build a binary classification model using Logistic Regression.
- Split and standardize the dataset.
- Evaluate the model with a confusion matrix and classification metrics.
- Tune the classification threshold.
- Explain the sigmoid function and interpret model coefficients.

## Dataset

The dataset `data.csv` is the Breast Cancer Wisconsin dataset. It contains 569 samples and 30 numeric features computed from digitized images of cell nuclei.

Key columns:

- `id`: unique sample identifier (dropped before training)
- `diagnosis`: target variable
  - `M` = malignant
  - `B` = benign
- 30 numeric features, including:
  - `radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`
  - `smoothness_mean`, `compactness_mean`, `concavity_mean`
  - `concave points_mean`, `symmetry_mean`, `fractal_dimension_mean`
  - Standard error and worst-case versions of the same measurements

The target was encoded as:

- `M` → 1 (malignant)
- `B` → 0 (benign)

## Tools and libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Workflow

### 1. Data loading and inspection

- Loaded `data.csv` with Pandas.
- Checked shape, data types, and missing values.
- Found and removed an empty trailing column created by a stray comma in the CSV, typically named `Unnamed: 32`.
- Dropped the `id` column because it has no predictive value.

### 2. Target encoding

- Mapped `diagnosis` from `M`/`B` to `1`/`0`.
- Verified the class distribution.

### 3. Train-test split

- Split the data into 80% training and 20% testing sets.
- Used `stratify=y` to preserve the malignant/benign ratio in both sets.
- Used `random_state=42` for reproducibility.

### 4. Feature standardization

- Applied `StandardScaler` to all features.
- Fitted the scaler only on training data to avoid data leakage.

### 5. Model training

- Trained a `LogisticRegression` model with `max_iter=1000`.
- Generated class predictions and predicted probabilities.

### 6. Model evaluation

- Built a confusion matrix.
- Computed accuracy, precision, recall, and F1-score.
- Computed ROC-AUC and plotted the ROC curve.

### 7. Threshold tuning

- Tested thresholds from 0.10 to 0.85 in steps of 0.05.
- Compared precision, recall, and F1 at each threshold.
- Selected the threshold with the best F1-score and compared it with the default 0.5.

### 8. Sigmoid function

Logistic regression computes a linear score:

\[
z = b_0 + b_1x_1 + b_2x_2 + \dots + b_nx_n
\]

It then converts the score into a probability using the sigmoid function:

\[
\sigma(z) = \frac{1}{1 + e^{-z}}
\]

- Large positive \(z\) produces a probability near 1 (malignant).
- Large negative \(z\) produces a probability near 0 (benign).
- \(z = 0\) produces a probability of 0.5.

The classification threshold decides where the probability becomes class 1. The default is 0.5, but it can be tuned to trade precision for recall.

## Results

| Metric | Default Threshold (0.50) | Tuned Threshold |
|---|---|---|
| Accuracy | 0.00 | 0.00 |
| Precision | 0.00 | 0.00 |
| Recall | 0.00 | 0.00 |
| F1 Score | 0.00 | 0.00 |
| ROC-AUC | 0.00 | — |

Replace the placeholder values with the actual results from your notebook.

## Confusion matrix interpretation

- True Negative: benign tumor correctly predicted as benign.
- False Positive: benign tumor predicted as malignant.
- False Negative: malignant tumor predicted as benign.
- True Positive: malignant tumor correctly predicted as malignant.

In a medical setting, false negatives are the most serious error because a malignant tumor would be missed.

## Key observations

- The model achieves very high accuracy, precision, and recall on this dataset.
- ROC-AUC is close to 1.0, meaning the classes are well separated.
- Malignant tumors tend to have larger values for radius, perimeter, area, concavity, and concave points.
- Lowering the threshold increases recall, which is preferable when missing a malignant case is costly.
- Raising the threshold increases precision, reducing false alarms.

## Coefficient interpretation

- A positive coefficient increases the log-odds of malignancy.
- A negative coefficient decreases the log-odds of malignancy.
- An odds ratio above 1 means higher odds of malignancy.
- An odds ratio below 1 means lower odds of malignancy.
- Features related to size and irregularity of cell nuclei usually have the strongest positive coefficients.

## Limitations

- Logistic regression assumes a linear relationship between features and the log-odds.
- Highly correlated features can make individual coefficients unstable.
- The dataset is relatively small and comes from a single source.
- High accuracy on this dataset does not guarantee performance on new clinical data.
- The model is for educational purposes and is not a medical diagnostic tool.

## Project structure

```text
task4-logistic-regression/
├── Task_4.ipynb
├── data.csv
├── requirements.txt
├── README.md

```

## How to run

1. Install the required libraries:

```bash
pip install -r requirements.txt
```

2. Place `data.csv` in the same folder as `Task_4.ipynb`.

3. Open the notebook:

```bash
jupyter notebook Task_4.ipynb
```

4. Run all cells from top to bottom.

## What I learned

- How to prepare a binary classification dataset.
- How to standardize features correctly without data leakage.
- How to train and evaluate a Logistic Regression classifier.
- How to read a confusion matrix and interpret precision and recall.
- How to tune the classification threshold.
- How the sigmoid function converts linear scores into probabilities.

## Author

Shobhish — BCA graduate specializing in AI/ML and Robotics
