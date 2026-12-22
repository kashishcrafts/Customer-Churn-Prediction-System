# Customer Churn Prediction System

Live demo (Streamlit Community Cloud): `https://<your-app>.streamlit.app` — replace with the deployed URL.

A Streamlit app that predicts whether a telecom customer is likely to leave, using the Telco Customer Churn dataset (IBM sample). It combines a small, explainable machine learning model with a dashboard for exploring what drives churn.

This is my own project. I built it to learn the whole machine learning path, from raw data to a working tool someone can actually click.

## What it does

- Predicts churn for one customer at a time from demographics, billing, and service details
- Shows a churn probability and a low, medium, or high risk label
- Points to the factors that most influence the prediction
- Keeps a prediction history you can download as CSV

## Why these choices

**Logistic Regression.** I chose it for three reasons. It is easy to explain to non-technical people. Its coefficients show directly which features push a customer toward churn, which fits the goal of helping retention decisions. And on this dataset it performs close to more complex models for a fraction of the complexity. The tradeoff is that it is a linear model, so it cannot capture subtle nonlinear interactions between features.

**Streamlit.** I wanted a dashboard in pure Python, with no separate frontend framework. Streamlit lets me turn a trained model into an interactive app quickly, and it handles the UI plumbing for me. Plotly charts slot into it without extra work.

**The model is a baseline, not a finished system.** It was trained on a public sample, not on production customer data. Treat its scores as directional. Before spending money on retention based on it, I would validate it on real historical data and ideally add cross-validation.

## Model performance

These are the scores from the run I used to build the shipped model:

| Metric | Score |
| --- | --- |
| Accuracy | 80.67% |
| ROC-AUC | 84.29% |
| Precision | 65% |
| Recall | 60% |
| F1 | 62% |

One honest caveat: the dataset is imbalanced, since about 26.5% of customers churn. Accuracy alone can look healthier than it is, so I also watch precision and recall. With the current threshold, the model favors precision over recall, meaning when it says churn, it is usually right, but it will miss some churners.

## What drives churn

These patterns come from the model's feature importance.

Higher churn risk:

- Fiber optic internet
- Electronic check payment
- Paperless billing
- Multiple lines

Lower churn risk:

- Having dependents
- One-year or two-year contracts
- Online security
- Tech support

## Screenshots

![Home dashboard](screenshots/home_dashboard.png)

![Prediction result](screenshots/prediction_churn.png)

![Feature importance](screenshots/feature_importance.png)

![Prediction history](screenshots/prediction_history.png)

## Project structure

```text
Customer-Churn-Prediction-System/
├── app.py                    # Streamlit app
├── requirements.txt
├── src/
│   └── predict.py            # Module for loading the model and scoring a customer
├── notebooks/
│   └── 01_data_understanding.ipynb
├── data/raw/Telco_customer_churn.xlsx
├── models/
│   ├── churn_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
├── screenshots/
└── predictions.csv            # History written by the app
```

## Run it locally

There is no hosted demo right now, so run it locally to try the app.

```bash
git clone https://github.com/kashishcrafts/Customer-Churn-Prediction-System.git
cd Customer-Churn-Prediction-System
python -m venv .venv
```

Activate the virtual environment, then install and run:

Windows:

```bash
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. I tested it with Python 3.13 and Streamlit 1.x.

## Known limitations

- The model is linear and was fitted on one public sample without cross-validation
- Prediction history is stored in a single local CSV; it is not a database, so it is not built for multiple users
- The dataset is from 2018, so its patterns may drift from current telecom behavior

## Possible next steps

- Add cross-validation and a proper train/test split so the reported scores are more trustworthy
- Replace the local CSV with a small database
- Add SHAP values to explore predictions per customer
- Retrain on fresh internal data with a monitoring loop

## About me

I'm Kashish Kalim Shaikh, a computer engineering student interested in machine learning, data engineering, and building things that are actually useful. You can reach me on GitHub as [kashishcrafts](https://github.com/kashishcrafts).
