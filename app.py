import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

app = FastAPI(title="Bad Debt Risk Predictor")

THRESHOLD = 0.55

# Load models & customer lookup table once at startup
histgb_pipe = joblib.load("models/histgb_pipeline.joblib")
cat_pipe = joblib.load("models/catboost_pipeline.joblib")

customers_df = pd.read_csv("models/customers.csv.gz")
customers_df["Customer"] = (
    customers_df["Customer"].astype(str).str.replace(r"\.0$", "", regex=True)
)

FEATURE_COLS = [c for c in customers_df.columns if c != "Customer"]

DISPLAY_COLS = [
    "AVG_CREDIT_SCORE",
    "RISK_SCORE",
    "SCORE_CR22",
    "NO_SCORE",
    "NO_ADDRESS_AT_MONTHS",
    "NO_MONTHS_OLDEST_ACCOUNT",
    "TOTAL_MISSED_PAYMENTS",
    "HAS_PRIOR_DEFAULT",
    "SCORE_GAP",
    "CD_OCCUPATION",
    "LICENCE_AVAILABLE",
]


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bad Debt Risk Predictor</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f4f7fa; margin: 0; padding: 32px; color: #1e293b; }
    .container { max-width: 820px; margin: 0 auto; background: #fff; padding: 28px; border-radius: 12px; box-shadow: 0 4px 18px rgba(0,0,0,0.08); }
    h1 { margin-top: 0; color: #1e5f8a; }
    .subtitle { color: #64748b; margin-bottom: 20px; }
    .search-row { display: flex; gap: 10px; margin-bottom: 12px; }
    input { flex: 1; padding: 12px; font-size: 16px; border: 1px solid #cbd5e1; border-radius: 8px; }
    button { padding: 12px 22px; font-size: 16px; background: #1e5f8a; color: #fff; border: none; border-radius: 8px; cursor: pointer; }
    button:hover { background: #164a6c; }
    .samples { font-size: 13px; color: #475569; margin-bottom: 22px; }
    .samples span { cursor: pointer; color: #1e5f8a; text-decoration: underline; margin-right: 10px; }
    .card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-top: 16px; background: #f8fafc; }
    .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px 20px; font-size: 14px; }
    .verdict-good { background: #dcfce7; color: #166534; padding: 14px 18px; border-radius: 8px; font-size: 20px; font-weight: bold; text-align: center; }
    .verdict-bad { background: #fee2e2; color: #991b1b; padding: 14px 18px; border-radius: 8px; font-size: 20px; font-weight: bold; text-align: center; }
    .metric-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px; }
    .metric-box { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; text-align: center; }
    .metric-val { font-size: 20px; font-weight: bold; color: #1e5f8a; margin-top: 4px; }
    .error { color: #b91c1c; font-weight: bold; margin-top: 12px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Bad Debt Prediction App</h1>
    <p class="subtitle">HistGradientBoosting &amp; CatBoost · Threshold = 0.55</p>

    <div class="search-row">
      <input id="custId" type="text" placeholder="Step 1: Enter Customer ID (e.g. 2985954782)" />
      <button onclick="predictCustomer()">Predict Risk</button>
    </div>

    <div class="samples">
      Try sample IDs:
      <span onclick="fillId('2985954782')">2985954782</span>
      <span onclick="fillId('3004348154')">3004348154</span>
      <span onclick="fillId('2974520122')">2974520122</span>
      <span onclick="fillId('2976543242')">2976543242</span>
    </div>

    <div id="error" class="error"></div>
    <div id="result" style="display:none;">
      <div class="card">
        <h3>Step 2: Customer Details</h3>
        <div id="details" class="grid"></div>
      </div>

      <div class="card">
        <h3>Steps 3 &amp; 4: Raw Risk Score &amp; 95% Confidence Interval</h3>
        <div class="metric-row">
          <div class="metric-box">
            <div>HistGB Raw Risk Score</div>
            <div id="histScore" class="metric-val"></div>
          </div>
          <div class="metric-box">
            <div>CatBoost Raw Risk Score</div>
            <div id="catScore" class="metric-val"></div>
          </div>
          <div class="metric-box">
            <div>95% Confidence Interval</div>
            <div id="ciBox" class="metric-val"></div>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>Step 5: Final Verdict</h3>
        <div id="verdict"></div>
      </div>
    </div>
  </div>

  <script>
    function fillId(id) {
      document.getElementById("custId").value = id;
    }

    async function predictCustomer() {
      const custId = document.getElementById("custId").value.trim();
      const errDiv = document.getElementById("error");
      const resDiv = document.getElementById("result");
      errDiv.textContent = "";
      resDiv.style.display = "none";

      if (!custId) {
        errDiv.textContent = "Please enter a Customer ID.";
        return;
      }

      const resp = await fetch(`/predict/${encodeURIComponent(custId)}`);
      const data = await resp.json();
      if (!resp.ok) {
        errDiv.textContent = data.detail || "Customer not found.";
        return;
      }

      const detailsDiv = document.getElementById("details");
      detailsDiv.innerHTML = "";
      for (const [k, v] of Object.entries(data.customer_details)) {
        detailsDiv.innerHTML += `<div><strong>${k}:</strong> ${v}</div>`;
      }

      document.getElementById("histScore").textContent = data.histgb_risk_score.toFixed(4);
      document.getElementById("catScore").textContent = data.catboost_risk_score.toFixed(4);
      document.getElementById("ciBox").textContent = `[${data.ci_lower.toFixed(4)}, ${data.ci_upper.toFixed(4)}]`;

      const vDiv = document.getElementById("verdict");
      if (data.verdict === "Bad Debt") {
        vDiv.className = "verdict-bad";
        vDiv.textContent = `BAD DEBT (High Risk — Score ${data.histgb_risk_score.toFixed(4)} >= 0.55)`;
      } else {
        vDiv.className = "verdict-good";
        vDiv.textContent = `GOOD DEBT (Low Risk — Score ${data.histgb_risk_score.toFixed(4)} < 0.55)`;
      }
      resDiv.style.display = "block";
    }
  </script>
</body>
</html>
"""


@app.get("/predict/{customer_id}")
def predict(customer_id: str):
    row = customers_df[customers_df["Customer"] == customer_id.strip()]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Customer ID '{customer_id}' not found.")

    X_row = row[FEATURE_COLS]

    # Step 3: Raw risk scores from HistGradientBoosting and CatBoost
    hist_prob = float(histgb_pipe.predict_proba(X_row)[0, 1])
    cat_prob = float(cat_pipe.predict_proba(X_row)[0, 1])

    # Step 4: 95% Confidence Interval across staged HistGB + CatBoost predictions
    X_proc = histgb_pipe.named_steps["prep"].transform(X_row)
    staged_probs = [
        float(p[0, 1]) for p in histgb_pipe.named_steps["model"].staged_predict_proba(X_proc)
    ][-20:]
    staged_probs.append(cat_prob)

    std_err = float(np.std(staged_probs, ddof=1))
    ci_lower = max(0.0, hist_prob - 1.96 * std_err)
    ci_upper = min(1.0, hist_prob + 1.96 * std_err)

    # Step 5: Final Verdict using 0.55 threshold
    verdict = "Bad Debt" if hist_prob >= THRESHOLD else "Good Debt"

    details = {"Customer ID": customer_id}
    for col in DISPLAY_COLS:
        if col in row.columns:
            val = row.iloc[0][col]
            details[col] = "N/A" if pd.isna(val) else (round(float(val), 2) if isinstance(val, (int, float, np.number)) else str(val))

    return {
        "customer_id": customer_id,
        "customer_details": details,
        "histgb_risk_score": round(hist_prob, 4),
        "catboost_risk_score": round(cat_prob, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "verdict": verdict,
    }
