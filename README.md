# Bad Debt Prediction App

An end-to-end credit risk prediction web application that predicts whether a customer is **Good Debt** or **Bad Debt** before a sale, built with **HistGradientBoosting**, **CatBoost**, **FastAPI**, **Docker**, and deployed on **Railway**.

## What It Does
1. **Enter Customer ID:** Looks up the customer record from the test dataset.
2. **Fetch Customer Details:** Displays key credit, payment, and account history features.
3. **Raw Risk Score:** Computes default probabilities from both `HistGradientBoosting` (`0.7732` ROC-AUC) and `CatBoost` (`0.2904` F1-score).
4. **95% Confidence Interval:** Displays the prediction confidence interval across boosted stages.
5. **Final Verdict:** Classifies the customer as **Good Debt** or **Bad Debt** using a business-tuned `0.55` probability threshold.

## Tech Stack
- **Machine Learning:** scikit-learn (`HistGradientBoostingClassifier`), CatBoost, pandas, joblib
- **Backend & UI:** FastAPI, Uvicorn, HTML/CSS/JavaScript
- **Deployment:** Docker, Railway

## Project Structure
- `app.py` — FastAPI backend and interactive web interface
- `models/` — Saved `HistGradientBoosting` and `CatBoost` pipelines + compressed customer lookup data
- `requirements.txt` — Pinned Python dependencies
- `Dockerfile` — Container build instructions for Railway
