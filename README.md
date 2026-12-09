# Credit Scoring Model

**CodeAlpha Machine Learning Internship | Task 1**

An end-to-end machine learning project that predicts an individual's **creditworthiness** (good / bad credit risk) from past financial data, with an interactive **Streamlit dashboard** (Credit Intelligence AI) for predictions, explainability and model evaluation.

<!-- Add a screenshot of the Overview page here -->
![Dashboard Overview](screenshots/overview.png)

## Live Demo
[Open the app](https://codealphacreditscoringmodel-hkrjoccbfgmujnnuuuncfl.streamlit.app/) | [Demo video](PASTE-LINKEDIN-VIDEO-LINK-HERE)

## Problem
Banks must decide whether to approve a loan. Approving a bad customer costs far more than rejecting a good one, so this project optimises not only accuracy but also a **business cost**.

## Dataset
German Credit Data (UCI Machine Learning Repository, loaded via OpenML `credit-g`): 1000 customers and 20 features such as checking status, credit history, duration, credit amount, savings, employment and age. The target is good (700) vs bad (300) credit risk.

## Approach
1. **Feature engineering**: `credit_per_month`, `log_credit_amount`
2. **Preprocessing pipeline**: StandardScaler (numeric) + OneHotEncoder (categorical)
3. **Models**: Logistic Regression, Random Forest, Gradient Boosting
4. **Tuning**: RandomizedSearchCV with 5-fold Stratified CV (metric: ROC-AUC)
5. **Cost-based threshold**: approving a bad loan is treated as 5x costlier than rejecting a good customer
6. **Evaluation**: Precision, Recall, F1-Score and ROC-AUC on a held-out test set
7. **Explainability**: permutation feature importance and SHAP (per-prediction waterfall)

## Results

Best model: **Random Forest**

| Metric | Value |
|---|---|
| Test ROC-AUC | 0.793 |
| CV ROC-AUC | 0.804 |
| Accuracy | 0.645 |
| Precision (good) | 0.897 |
| Recall (good) | 0.557 |
| F1-Score (good) | 0.687 |
| Recall (bad) | 0.85 |

> **Why is accuracy only 64.5%?** The decision threshold is chosen using a business cost, not accuracy. The model deliberately catches **85% of bad applicants** (high bad-class recall) and approves only when it is confident, so some good customers are rejected. The close match between test ROC-AUC (0.793) and CV ROC-AUC (0.804) shows the model is not overfitting.

![ROC Curve](reports/roc_curve.png)
![Confusion Matrix](reports/confusion_matrix.png)
![Feature Importance](reports/feature_importance.png)

## Dashboard Features
- **Overview**: best model, key metrics and model comparison
- **Credit Prediction**: enter applicant details, get good/bad probability, risk level, approve/reject decision and a risk gauge
- **SHAP Explainability**: see which features pushed a prediction up or down
- **Model Performance**: cross-validation results, classification metrics, ROC curve, confusion matrix
- **Prediction History**: log of predictions in the session with CSV download
- **Reports**: download each prediction as CSV or PDF

<!-- Add 2-3 more screenshots here -->
![Credit Prediction](screenshots/prediction.png)
![SHAP Explainability](screenshots/shap.png)
![Model Performance](screenshots/performance.png)

## Project Structure
```
CodeAlpha_CreditScoringModel/
├── Scroing.py            # training, tuning, evaluation, reports
├── app.py                # Streamlit dashboard
├── predict.py            # score new customers with the saved model
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml       # dashboard theme
├── models/               # saved model (credit_model.joblib)
├── reports/              # plots + metrics.json
└── screenshots/          # dashboard screenshots
```

## How to Run
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

python Scroing.py              # trains the models, saves model + reports
python predict.py              # demo predictions in the terminal
python -m streamlit run app.py # launches the dashboard
```
Internet is needed the first time to download the dataset.

## Tech Stack
Python, scikit-learn, pandas, NumPy, SHAP, Plotly, Matplotlib, Streamlit, ReportLab, joblib

## Disclaimer
This is a machine learning estimate for learning purposes, not a real credit score or a guaranteed loan decision.

## Author
**Sujit Kumar**
CodeAlpha Machine Learning Intern
[LinkedIn](PASTE-LINKEDIN-URL) | [GitHub](PASTE-GITHUB-URL)
