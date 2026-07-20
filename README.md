# Customer Churn Prediction

Predicts whether a subscription customer will churn, using a Random Forest
classifier trained on customer usage, billing, and support-interaction data.

## Overview

This project walks through a full classification pipeline in a single
notebook:

1. Load and inspect the dataset
2. Clean missing values
3. Explore the churn class balance
4. Encode categorical features
5. Split into train/test sets and scale features
6. Train a Random Forest classifier
7. Evaluate with accuracy, a classification report, and a confusion matrix
8. Rank features by importance

## Dataset

[Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset)
on Kaggle (file: `customer_churn_dataset-training-master.csv`) — roughly
440,000 rows with these columns:

| Column | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Age | Customer age |
| Gender | Male / Female |
| Tenure | Months as a customer |
| Usage Frequency | How often the service is used |
| Support Calls | Number of support calls made |
| Payment Delay | Days payment was delayed |
| Subscription Type | Basic / Standard / Premium |
| Contract Length | Monthly / Quarterly / Annual |
| Total Spend | Total amount spent |
| Last Interaction | Days since last interaction |
| Churn | Target: 1 = churned, 0 = retained |

Download the CSV from Kaggle and place it in the project folder (or update
the file path in the first cell — it currently points at
`/content/customer_churn_dataset-training-master.csv`, the default path
when uploading a file in Google Colab).

## Requirements

- Python 3.9+
- Packages listed in `requirements.txt`

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```

## Usage

Open `shiyam.ipynb` in Jupyter or Google Colab and run all cells:

```bash
jupyter notebook shiyam.ipynb
```

Make sure the dataset CSV is either uploaded to Colab's `/content/` folder
or the file path in the first cell is updated to point at your local copy.

## Methodology

- **Missing values** are dropped (`dataset.dropna()`).
- **Categorical encoding**: `Gender`, `Subscription Type`, and
  `Contract Length` are label-encoded.
- **Features**: all columns except `CustomerID` (identifier) and `Churn`
  (target).
- **Split**: 80% train / 20% test, `random_state=0`.
- **Scaling**: `StandardScaler` fit on the training set, applied to both.
- **Model**: `RandomForestClassifier(random_state=0)` with default
  hyperparameters.

## Results

| Metric | Score |
|---|---|
| Accuracy | 1.00 |
| Precision (both classes) | 1.00 |
| Recall (both classes) | 1.00 |
| F1-score (both classes) | 1.00 |

Confusion matrix:

```
[[38037     1]
 [   17 50111]]
```

**Top features by importance:**

| Feature | Importance |
|---|---|
| Support Calls | 0.313 |
| Total Spend | 0.222 |
| Age | 0.144 |
| Payment Delay | 0.138 |
| Contract Length | 0.089 |
| Last Interaction | 0.041 |
| Gender | 0.038 |
| Tenure | 0.010 |
| Usage Frequency | 0.004 |
| Subscription Type | 0.002 |

> **Note on the near-perfect accuracy:** this dataset's classes are
> unusually well separated (a known property of this particular Kaggle
> dataset — it's synthetically generated), which is why a default Random
> Forest reaches ~100% accuracy so easily. Treat this as a demonstration of
> the pipeline rather than a benchmark you'd expect on real-world churn
> data, where 100% accuracy is a red flag for data leakage or duplicate
> records between train and test rather than a genuinely solved problem.

## Files

- `subash.ipynb` — the full notebook (data loading → preprocessing → training → evaluation)
- `requirements.txt` — Python dependencies

## License

MIT — feel free to use, modify, and share.
