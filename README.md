# 🛡️ AI Risk Manager — Razorpay AI Builder 2026

A defensive AI/ML prototype for screening potentially risky payment transactions.

## Problem

Payment systems need to identify suspicious transactions quickly without treating every unusual transaction as fraud. A useful risk system should produce:

- a measurable risk score
- a clear risk level
- a recommended next action
- human-readable reasons
- honest evaluation metrics on unseen test data

## Solution

This project uses a **Random Forest classifier** trained on synthetic transaction-risk data. The application combines:

1. ML probability → quantitative risk score
2. Transparent risk signals → explainability
3. Risk bands → LOW / MEDIUM / HIGH
4. Bounded actions → allow, step-up verification, or manual review

The system is **defense-only**: it does not perform payments, attack systems, or provide offensive fraud instructions.

## Architecture

```text
User transaction
      |
      v
Streamlit UI
      |
      v
Feature extraction
      |
      +----------------------+
      |                      |
      v                      v
Random Forest ML       Explainable rules
      |                      |
      +----------+-----------+
                 v
          Risk score + reasons
                 |
                 v
      LOW / MEDIUM / HIGH
                 |
                 v
   Bounded recommended action
```

## Tech Stack

- Python
- Streamlit
- Pandas / NumPy
- Scikit-learn
- Random Forest
- Synthetic transaction-risk dataset

## Run locally

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The browser will open the local Streamlit application.

## Evaluation

The model uses a train/test split and reports:

- Precision
- Recall
- F1 score
- Confusion matrix internally

The metrics shown in the app are calculated on a held-out synthetic test set.

## Important limitation

This is a buildathon prototype, not a production fraud engine. The training data is synthetic. A production system would require validated historical data, careful false-positive cost analysis, drift monitoring, privacy controls, human review workflows, audit logs, and calibrated thresholds.

## Buildathon alignment

Track: **AI Risk Manager**

Focus: fraud/risk detection and defensive transaction monitoring.

The project intentionally keeps the final decision bounded and explainable rather than allowing an AI model to autonomously take irreversible financial actions.
