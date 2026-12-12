<div align="center">

<img src="assets/sentinel-hero.svg" alt="SENTINEL AI — AI-powered fraud and payment risk intelligence" width="100%" />

# SENTINEL AI
### AI-Powered Fraud & Payment Risk Intelligence

**Detect suspicious patterns. Retrieve trusted guidance. Explain risk. Keep humans in control.**

[![Live Demo](https://img.shields.io/badge/OPEN-LIVE%20DEMO-14b8a6?style=for-the-badge&logo=render&logoColor=white)](https://ai-risk-manager-th7e.onrender.com)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![RAG](https://img.shields.io/badge/RAG-TF--IDF-0F766E?style=for-the-badge)](#rag--optional-llm-investigation-copilot)
[![LLM](https://img.shields.io/badge/LLM-Optional%20OpenAI-7C3AED?style=for-the-badge)](#rag--optional-llm-investigation-copilot)

[Product Workspace](#-product-workspace) · [Architecture](#-system-architecture) · [Technology](#-technology-stack) · [Setup](#-run-locally) · [Safety](#-prototype-boundaries)

</div>

---

## ◈ Project Overview

Sentinel AI is an AI-assisted fraud intelligence prototype for transaction screening and analyst investigation. It brings together a Random Forest risk classifier, transparent screening rules, a local retrieval-augmented generation (RAG) knowledge assistant, optional LLM synthesis, simulated IoT telemetry anomaly detection, and a SQLite audit store.

The goal is to demonstrate how multiple AI and software components can support a responsible investigation workflow—not to autonomously make financial decisions.

> **Prototype disclosure:** This project uses synthetic transaction data and simulated IoT events. It is not connected to Razorpay, a bank, a payment gateway, a production device fleet, or a live fraud database. It cannot authorize, reject, hold, or block payments.

## ◈ Product Workspace

The application includes 10 focused workspaces with a dark fintech interface, analyst navigation, interactive visualizations and exportable review data.

| Workspace | Capability |
|---|---|
| **Overview** | Screening KPIs, risk distribution, recent activity and model health. |
| **Fraud Analysis** | Scores one transaction and explains its risk band, rule signals and suggested review action. |
| **Transaction Explorer** | Searches, filters and inspects screened transaction records. |
| **Case Review** | Human review workflow for medium/high-risk candidates with analyst decisions and notes. |
| **Batch Screening** | Scores CSV batches (up to 10,000 rows) and exports enriched results. |
| **Model Lab** | Precision, recall, F1, confusion matrix and feature importance. |
| **AI Investigation Assistant** | Retrieves relevant fraud knowledge locally, then optionally uses an LLM to draft a grounded analyst response. |
| **IoT Signal Lab** | Generates synthetic device telemetry and applies Isolation Forest anomaly detection. |
| **Audit & History** | Displays persisted assessment records and analyst notes stored in local SQLite. |
| **System Architecture** | Visualizes the transaction screening pipeline and connected intelligence modules. |

## ◈ System Architecture

```mermaid
flowchart TD
    A[Transaction Input / CSV] --> B[Validation & Feature Engineering]
    B --> C[Random Forest Classifier]
    B --> D[Transparent Rule Checks]
    C --> E[Risk Probability]
    D --> F[Readable Signals]
    E --> G[Risk Band & Suggested Action]
    F --> G
    G --> H[Human Case Review]
    H --> I[(SQLite Audit Store)]

    J[Fraud Question] --> K[TF-IDF Retriever]
    L[Local Fraud Playbook] --> K
    K --> M[Retrieved Context]
    M --> N{API key provided?}
    N -->|Yes| O[Optional OpenAI LLM]
    N -->|No| P[Local Retrieval Output]
    O --> Q[Analyst Copilot Response]
    P --> Q

    R[Synthetic IoT Telemetry] --> S[Isolation Forest]
    S --> T[Anomaly Flags]
    T --> H
```

### 01 — Machine-learning risk scoring

- Random Forest classifier trained on 5,000 generated synthetic records.
- Seven transaction/account features: amount, velocity, failed attempts, account age, device changes, international flag and new-device flag.
- Held-out evaluation with precision, recall, F1 and confusion matrix.
- Configured rules produce readable screening signals alongside the model score.

### 02 — RAG + optional LLM investigation copilot

- The editable `knowledge_base/fraud_playbook.md` contains guidance on velocity, device changes, payment failures, human review, model drift and telemetry.
- TF-IDF retrieval ranks relevant snippets before response generation.
- If an analyst supplies an OpenAI API key, retrieved context can be passed to an optional LLM (default model: `gpt-4o-mini`; configurable with `SENTINEL_LLM_MODEL`).
- Without a key, local retrieval still works.
- The API key is entered at runtime and is not stored by this application.

**RAG note:** The current retriever is a lightweight local TF-IDF implementation, not a hosted vector database or embedding-based semantic search system.

### 03 — IoT telemetry anomaly lab

- Generates clearly labelled synthetic device events: request rate, authentication failures, temperature, battery and signal strength.
- Injects simulated abnormal patterns for demonstration.
- Uses Scikit-learn Isolation Forest to flag unusual observations.
- No physical devices, sensor feeds or device identities are connected.

### 04 — Persistent case and audit records

- SQLite stores individual assessments, explicitly saved batch screenings and analyst notes across Streamlit reruns and local app restarts.
- The database path can be changed with `SENTINEL_DB_PATH`.
- Cloud hosting requires a persistent disk or managed database; ephemeral container filesystems may lose SQLite data after restarts or redeploys.

## ◈ Risk Bands

| Score | Band | Illustrative response |
|---:|---|---|
| 0–39.9 | **LOW** | Allow and monitor |
| 40–69.9 | **MEDIUM** | Step-up verification |
| 70–100 | **HIGH** | Hold for manual review |

The displayed score is the classifier's predicted probability expressed as a percentage. These bands are prototype thresholds and must be calibrated and independently validated before any real-world use.

## ◈ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/prakriti-02/ai-risk-manager.git
cd ai-risk-manager
```

### 2. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Sentinel AI

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

### Optional — Enable LLM synthesis

The AI Investigation Assistant works in local retrieval mode without an API key. To enable LLM synthesis, enter an OpenAI API key in the assistant page. Alternatively, set an environment variable before starting the app.

**Windows PowerShell**
```powershell
$env:OPENAI_API_KEY="your-api-key"
streamlit run app.py
```

**macOS / Linux**
```bash
export OPENAI_API_KEY="your-api-key"
streamlit run app.py
```

Never commit a real API key to GitHub or place it in source code.

## ◈ Technology Stack

| Layer | Technology | Role |
|---|---|---|
| Application | Python, Streamlit | Interactive analyst workspace |
| Data | Pandas, NumPy | Validation, tabular processing and simulation |
| Supervised ML | Scikit-learn Random Forest | Transaction risk classification |
| Unsupervised ML | Isolation Forest | Simulated IoT anomaly detection |
| RAG retrieval | TF-IDF, cosine similarity | Local knowledge retrieval |
| LLM | OpenAI Python SDK (optional) | Context-grounded response synthesis |
| Visualization | Plotly | Interactive charts and 3D architecture |
| Persistence | SQLite | Local assessment and analyst-note audit trail |
| Testing | Pytest | Core service and app smoke tests |

## ◈ Repository Structure

```text
ai-risk-manager/
├── app.py
├── sentinel_intelligence.py
├── requirements.txt
├── knowledge_base/
│   └── fraud_playbook.md
├── tests/
│   ├── test_sentinel_intelligence.py
│   └── test_app_smoke.py
├── assets/
│   └── sentinel-hero.svg
├── architecture.md
├── sample_demo.txt
└── README.md
```

## ◈ Prototype Boundaries & Responsible Use

- **Synthetic transaction data:** no real customer or cardholder records are used.
- **Simulated IoT:** telemetry is generated locally; no real hardware is connected.
- **Optional external LLM:** only used when a user supplies an API key and submits a question.
- **No live payment integration:** no Razorpay or bank API is connected.
- **No automated payment action:** the system cannot approve, reject, hold or block transactions.
- **Local persistence:** SQLite is not a production multi-user database; cloud persistence needs explicit infrastructure.
- **Model limitations:** synthetic evaluation is not evidence of real-world detection quality.
- **Human accountability:** outputs are decision-support signals, not proof or a final verdict.

A production-grade system would need representative and lawfully sourced data, secure authentication and authorization, encryption and secrets management, a managed database, queue-based event ingestion, authenticated device telemetry, model calibration, drift monitoring, explainability validation, audit controls, privacy review, incident response and independent security testing.

## ◈ Roadmap

- [x] Multi-page transaction screening workspace.
- [x] Local TF-IDF RAG knowledge retrieval.
- [x] Optional LLM-assisted investigation response.
- [x] Synthetic IoT telemetry and Isolation Forest anomaly lab.
- [x] SQLite persistence for assessments and analyst notes.
- [x] Automated tests for retrieval, validation, IoT simulation and persistence.
- [x] GitHub Actions workflow for automated checks.
- [ ] Add secure analyst authentication and role-based access.
- [ ] Add managed database and authenticated event ingestion.
- [ ] Add embedding-based retrieval and source versioning.
- [ ] Add validated SHAP explanations and model monitoring.
- [ ] Integrate a real payment sandbox and device simulator only with authorized credentials.
- [ ] Perform security, privacy and performance reviews before production use.

## ◈ Author

**Prakriti Jain** · [GitHub @prakriti-02](https://github.com/prakriti-02)

[Project Repository](https://github.com/prakriti-02/ai-risk-manager) · [Live Demo](https://ai-risk-manager-th7e.onrender.com)

---

<div align="center">

### Detect the signal. Retrieve the knowledge. Explain the risk.

**Keep the decision accountable.**

<sub>Built as a defensive AI/ML fraud-intelligence prototype.</sub>

</div>
