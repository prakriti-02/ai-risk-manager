# SENTINEL AI — 5-Minute Project Walkthrough

## 0:00–0:35 — Problem

“Payment teams need to identify unusual transaction patterns without treating every unusual customer action as fraud. A single risk score is not enough: an analyst also needs context, traceable signals and a review trail.”

## 0:35–1:15 — What I built

“I built SENTINEL AI, an AI-assisted fraud and payment-risk intelligence prototype. It brings transaction screening, a retrieval-grounded investigation assistant, simulated device anomaly analysis and analyst audit history into one Streamlit workspace.

The prototype uses synthetic data. It is not connected to Razorpay or a live payment system and it never executes payment decisions.”

## 1:15–2:20 — Transaction screening demo

“I’ll start with Fraud Analysis. The input includes amount, transaction velocity, failed attempts, account age, device changes, international status and new-device status.

A Random Forest model trained on generated examples estimates a risk probability. The interface shows the risk band and the transparent rule signals that were triggered. The score and rule signals are separate: the rules are readable screening indicators, not SHAP explanations or proof of fraud.

Next, Batch Screening accepts a CSV using the same seven required fields, scores up to 10,000 rows and lets me export the enriched results.”

## 2:20–3:10 — Investigation assistant

“The AI Investigation Assistant retrieves relevant sections from a local Markdown fraud playbook using TF-IDF and cosine similarity. It works locally without an API key. If an analyst supplies their own OpenAI API key, the retrieved context can be passed to an optional LLM for a grounded draft response.

The assistant is an analyst aid. It is instructed to stay within retrieved context, state uncertainty and avoid final payment decisions.”

## 3:10–3:45 — IoT and review workflow

“The IoT Signal Lab generates clearly labelled synthetic device telemetry and uses Isolation Forest to flag unusual patterns. These are simulated events, not physical sensor readings.

Medium- and high-risk transaction assessments can be reviewed in Case Review. An analyst can save an outcome and note, and the assessment and notes are stored in SQLite for the Audit & History page.”

## 3:45–4:30 — Engineering

“The app is built with Python, Streamlit, pandas, NumPy, scikit-learn and Plotly. The intelligence services are separated into their own module. The repository includes a Dockerfile, environment-variable example, pytest tests and a GitHub Actions workflow. The UI also includes a system architecture view and a documented prototype boundary.”

## 4:30–5:00 — Limitations and next steps

“The model is trained on synthetic labels, so its held-out metrics do not establish real-world fraud performance. The local TF-IDF retriever is intentionally lightweight, the IoT stream is simulated, and SQLite needs persistent storage when hosted.

A production path would require governed and representative data, calibration, security and access controls, privacy review, monitoring, durable managed storage, and integration testing with approved payment systems. Human review would remain part of the decision process.”

## Closing

“The core idea behind SENTINEL AI is to connect risk scoring with context and accountability: detect unusual patterns, explain the available signals, retrieve relevant guidance and keep a review trail—without pretending a prototype can make financial decisions.”
