# Telecom Customer Churn: Data Audit, EDA and Baseline Classifiers

## Contents
- `IDS_CCP.ipynb`: the full pipeline (data audit, leak-free preparation, EDA, hypothesis tests, preprocessing comparison, Logistic Regression and KNN, evaluation, bootstrap intervals, cost analysis, interpretation).
- `figures/`: all figures produced by the notebook.
- `requirements.txt`: Python dependencies.

## Dataset acquisition
IBM *Telco Customer Churn* sample: 7,043 customers, 21 columns, binary `Churn` label.
Source: https://github.com/IBM/telco-customer-churn-on-icp4d (Apache-2.0 licensed repository); also mirrored on Kaggle.
The notebook uses `data/Telco-Customer-Churn.csv` if present (or a copy of the Kaggle file named `WA_Fn-UseC_-Telco-Customer-Churn.csv` next to the notebook) and otherwise downloads it automatically. Manual download:
```
mkdir -p data
curl -L -o data/Telco-Customer-Churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```
No confidential data is included.

## How to reproduce
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute IDS_CCP_improved.ipynb --output IDS_CCP_improved.ipynb
```
Or open the notebook in Jupyter/Colab and choose *Restart & Run All* (about one minute). All randomness uses `RANDOM_STATE = 42`.

## Key design decisions
- Stratified 80/20 split **before** any learned transformation; imputation, scaling and one-hot encoding are inside scikit-learn Pipelines.
- Feature set, K (KNN) and decision thresholds are chosen from training-set cross-validation only; the test set is used once for the final scores.
- Metrics: confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC, bootstrap confidence intervals, and cost under several FN:FP ratios.
