# ChurnGuard: Customer Churn Prediction & Analytics Platform
**Live demo:** https://churnguard-pro.streamlit.app

Educational app that estimates which telecom customers are at risk of churning.
It does **not** predict when a customer will leave.

## Setup (Windows, PowerShell)
Needs Python 3.12 or 3.13. Run these inside the ChurnGuard folder.

    py -m venv venv
    .\venv\Scripts\python.exe -m pip install -r requirements.txt
    .\venv\Scripts\python.exe -m src.train
    .\venv\Scripts\python.exe -m unittest discover tests
    .\venv\Scripts\python.exe -m streamlit run app.py

## Screenshots

### Overview
![Overview dashboard](screenshots/overview.png)

### Churn Analytics
![Churn analytics](screenshots/analytics.png)

### Model Performance
![Model performance](screenshots/models.png)

### Churn Prediction
![Prediction result](screenshots/prediction.png)

### High-Risk Customers
![High-risk customers](screenshots/risk.png)

## How the files connect
| File | Role |
|---|---|
| src/config.py | Paths, columns, thresholds |
| src/preprocessing.py | Load, clean, scale and encode |
| src/evaluation.py | Metrics and threshold choice |
| src/train.py | Trains, compares, saves models, metrics and risk scores |
| src/predict.py | Load, validate, predict, explain |
| src/insights.py | Data summaries and retention ideas |
| src/ui.py | Cards, charts and cached loaders |
| app.py | Navigation and sidebar |
| assets/ | style.css and the sidebar logo |
| pages/ | The seven screens |

## Method
- 80/20 stratified split. Preprocessing is inside the pipeline, so it is fitted on training data only.
- Blank TotalCharges (11 rows, all tenure 0) are set to 0.
- No class weighting. Each model's cut-off maximises F1 on out-of-fold training predictions.
- The model with the higher cross-validated ROC-AUC is selected.
- Risk list scores are out-of-fold. Explanations change one feature at a time to the typical value.

## Results (held-out test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (selected) | 0.759 | 0.533 | 0.730 | 0.616 | 0.842 |
| Random Forest | 0.775 | 0.557 | 0.741 | 0.636 | 0.842 |

The models are practically tied (cross-validated ROC-AUC 0.846 vs 0.845). Random Forest scored
slightly higher on several test metrics; the choice was made on training data, and Logistic
Regression is also simpler to explain.

## Limitations
- One snapshot dataset: no timing and no causal conclusions.
- Probability calibration has not been checked separately.
- Risk bands (30% and 60%) are display choices, not validated business rules.
- Retention ideas are hand-written rules and are untested.

## Load safety
Only load .pkl files you created yourself.
