# Customer Churn Prediction — Telecom

Predicting which telecom customers are likely to churn (leave the service) using usage and demographic data, with a tuned Gradient Boosting classifier.

## Overview

Telecom companies lose significant recurring revenue when customers churn. This project builds a classification model to identify customers at risk of churning **before** they leave, so the business can act with retention offers, support outreach, or pricing adjustments.

**Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 21 features (demographics, account info, services subscribed).

## Project Workflow

| Phase | What was done |
|---|---|
| 1. Data Loading | Loaded and inspected the dataset (shape, dtypes, target distribution) |
| 2. Data Cleaning | Fixed `TotalCharges` dtype, dropped 11 rows with missing values, dropped `customerID`, encoded target to 0/1 |
| 3. EDA | Explored churn rate against contract type, tenure, monthly charges, and internet service type |
| 4. Feature Engineering | One-hot encoded categorical variables, scaled numerical features, 80/20 train-test split |
| 5. Baseline Model | Trained a Decision Tree classifier as baseline |
| 6. Improved Model | Trained Gradient Boosting, addressed class imbalance with sample weighting |
| 7. Hyperparameter Tuning | GridSearchCV with 5-fold cross-validation, optimized for recall |
| 8. Feature Importance | Identified and visualized top churn predictors |
| 9. Final Evaluation | ROC-AUC curve and final business interpretation |

## Key Findings

**Top churn predictors:**
1. **Contract type** — month-to-month customers churn far more than those on 1–2 year contracts
2. **Tenure** — churn risk is highest in the first 0–10 months
3. **Monthly charges** — churn peaks in the $60–$100 range
4. **Internet service type** — Fiber optic customers churn more than DSL, despite paying a premium

## Final Model Performance

| Metric | Score |
|---|---|
| Accuracy | 73% |
| Recall (churners) | 82% |
| ROC-AUC | 0.833 |

Recall was prioritized over raw accuracy — missing a real churner (false negative) is more costly to the business than flagging a loyal customer who doesn't churn (false positive).

## Business Recommendations

- Incentivize migration from month-to-month to longer-term contracts
- Focus retention efforts on customers in their first 10 months
- Investigate and improve Fiber optic service quality
- Review pricing strategy for the $60–$100 monthly bracket

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn (DecisionTreeClassifier, GradientBoostingClassifier, GridSearchCV)
- Matplotlib, Seaborn

## How to Run

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```

If the dataset isn't included in this repo, download it from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in a `data/` folder.

## Project Structure

```
customer-churn-prediction/
├── README.md
├── churn_prediction.ipynb
├── requirements.txt
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
└── .gitignore
```
