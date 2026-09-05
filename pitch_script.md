# 5-Minute Pitch Script — AI Risk Manager

## 0:00–0:30 — Problem

"Hi, I built an AI Risk Manager for payment transaction screening.

The problem is that payment platforms have to detect suspicious transactions quickly, but simply blocking unusual transactions creates false positives and hurts genuine customers.

So the goal of my project is to estimate transaction risk, explain the major risk signals, and recommend a bounded next action."

## 0:30–1:20 — Solution

"The system takes transaction-level signals such as amount, transaction velocity, failed attempts, account age, device changes, international status and whether the device is new.

A Random Forest model converts these signals into a probability of risk.

That probability is converted into a 0-to-100 risk score and grouped into Low, Medium or High Risk."

## 1:20–2:40 — Live Demo

"Here is the application.

I can enter a transaction amount and behavioral signals.

For a normal transaction, the system can return a low risk score and recommend allowing the transaction while monitoring it.

Now I will increase suspicious signals such as high velocity, multiple failed attempts, a new account, and multiple device changes.

The score increases and the system can recommend step-up verification or manual review.

Importantly, the interface also shows why the transaction was flagged. This makes the model output easier for a reviewer to understand."

## 2:40–3:30 — Technical Architecture

"The application is built with Python and Streamlit.

The model is a Random Forest classifier from scikit-learn.

The training data is synthetic and generated with a fixed seed so the experiment is reproducible.

I use a train-test split and report precision, recall and F1 score on the held-out test set.

The final decision is not an unconstrained AI action. The ML score is combined with transparent rules for explanations and bounded recommendations."

## 3:30–4:20 — Challenges

"One challenge was balancing model prediction with explainability.

A pure black-box score would not tell a risk analyst why a transaction was suspicious. I solved this by keeping the ML probability for scoring and using explicit risk signals to provide human-readable explanations.

Another challenge was avoiding overclaiming performance. Since this prototype uses synthetic data, I report test-set metrics but clearly state that the model is not production-ready."

## 4:20–5:00 — Closing

"The next version would use real anonymized transaction data, calibrated thresholds based on false-positive cost, drift monitoring, audit logs and a human-review workflow.

The key idea is simple: detect risk early, explain why it was detected, and take the safest bounded action.

Thank you."
