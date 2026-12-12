<!-- Sentinel AI | README -->

<div align="center">

# ◈ SENTINEL AI
### AI-Powered Fraud & Payment Risk Intelligence

**Screen suspicious transactions. Understand risk signals. Support accountable human decisions.**

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
<img src="https://img.shields.io/badge/Random%20Forest-2563EB?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Machine Learning"/>
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
<img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly"/>
<img src="https://img.shields.io/badge/Prototype-Synthetic%20Data-0F766E?style=for-the-badge" alt="Prototype"/>

[Overview](#-the-project) · [Features](#-product-workspace) · [Architecture](#-how-it-works) · [Setup](#-get-started) · [Limitations](#-responsible-use)

</div>

---

## ✦ The project

**Sentinel AI** is a defensive transaction-risk screening prototype built with Python, scikit-learn, Streamlit and Plotly. It estimates a transaction's risk probability using a Random Forest classifier, surfaces transparent rule-based risk signals, and recommends a bounded next step for human review.

The goal is not just to show a risk score. It is to make the screening process easier to inspect: **what went into the model, what signals were triggered, and what action is suggested next.**

> **Prototype notice:** This project uses generated synthetic data. It is not integrated with Razorpay or any live payment gateway and does not process, authorize, hold or block payments.

## ✦ Product workspace

The app contains seven focused sections:

| Section | Purpose |
|---|---|
| **Overview** | Session screening summary, risk distribution and model health. |
| **Fraud Analysis** | Assess one transaction and inspect its score, risk band, signals and suggested action. |
| **Transaction Explorer** | Search, filter and inspect screened transactions from the current session. |
| **Case Review** | Review medium/high-risk candidates and save temporary analyst notes. |
| **Batch Screening** | Upload a CSV, score up to 10,000 rows and export results. |
| **Model Lab** | View precision, recall, F1, confusion matrix and feature importance. |
| **System Architecture** | Explore the interactive 3D model-to-decision pipeline. |

### Screening journey

1. **Enter** transaction and account-behaviour details.
2. **Score** the transaction with the trained Random Forest model.
3. **Inspect** the transparent screening rules that were triggered.
4. **Review** the suggested next step; a human remains responsible for decisions.

## ✦ How it works

```mermaid
flowchart TD
    A["Transaction details"] --> B["Feature validation"]
    B --> C["Random Forest classifier"]
    B --> D["Transparent screening rules"]
    C --> E["Predicted risk probability"]
    E --> F["Risk score · 0–100"]
    D --> G["Readable risk signals"]
    F --> H["Risk band"]
    G --> I["Analyst context"]
    H --> J["Suggested next step"]
    I --> K["Sentinel AI workspace"]
    J --> K
```

### Risk bands

| Score | Classification | Suggested response |
|---:|---|---|
| 0–39.9 | 🟢 **LOW** | Allow and monitor |
| 40–69.9 | 🟠 **MEDIUM** | Step-up verification |
| 70–100 | 🔴 **HIGH** | Hold for manual review |

The risk score is the model's predicted probability expressed as a percentage. These recommendations are illustrative and do not trigger real payment actions.

## ✦ Model inputs

Seven features are used by the classifier:

| Feature | Meaning |
|---|---|
| `amount` | Transaction amount in INR |
| `velocity` | Transactions in the last 10 minutes |
| `failed_attempts` | Failed payment attempts |
| `account_age_days` | Account age in days |
| `device_changes` | Device changes in the last 24 hours |
| `international` | International transaction flag (0/1) |
| `new_device` | New device flag (0/1) |

The explanation panel uses configured threshold rules (for example, high velocity, repeated failures or a new device). These are **not SHAP values** and should not be treated as causal explanations of the Random Forest model.

## ✦ Model & evaluation

| Configuration | Implementation |
|---|---|
| Generated dataset | 5,000 synthetic records |
| Train/test split | 75% / 25%, stratified |
| Estimator | `RandomForestClassifier` |
| Trees | 180 |
| Maximum depth | 9 |
| Class weighting | Balanced |
| Random seed | 42 |
| Evaluation | Precision, recall, F1 and confusion matrix |

The Model Lab computes its metrics on a held-out synthetic test split at a 0.5 probability threshold. No fixed accuracy claim is made here. **Performance on synthetic data does not establish real-world fraud-detection performance.**

## ✦ Batch CSV format

Download the sample CSV template from the Batch Screening page. The file must contain these columns:

```csv
amount,velocity,failed_attempts,account_age_days,device_changes,international,new_device
1500,1,0,365,0,0,0
25000,8,4,7,3,1,1
```

The app checks required columns and numeric values, supports up to 10,000 rows per upload, displays risk-band counts and allows the scored data to be downloaded.

## ✦ Get started

### 1. Clone

```bash
git clone https://github.com/prakriti-02/ai-risk-manager.git
cd ai-risk-manager
```

### 2. Create a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies and run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually **http://localhost:8501**).

## ✦ Repository structure

```text
ai-risk-manager/
├── app.py             # Streamlit workspace, model and screening workflow
├── requirements.txt   # Python dependencies
├── architecture.md    # Architecture overview and safety boundary
├── sample_demo.txt    # Example low-risk and higher-risk inputs
└── README.md          # Project documentation
```

## ✦ Technology

- **Python** — application and model workflow
- **Streamlit** — interactive multi-section workspace
- **scikit-learn** — Random Forest classifier and evaluation metrics
- **Pandas / NumPy** — data preparation and analysis
- **Plotly** — interactive charts and 3D architecture visualization

## ✦ Responsible use

- **Synthetic data only:** no real customer, cardholder or Razorpay transaction records are used.
- **No payment gateway connection:** the app has no live Razorpay integration.
- **No payment execution:** it cannot authorize, reject, hold or block real payments.
- **Session-only history:** screening records and review notes are stored in Streamlit session state, not a persistent database.
- **Prototype explanations:** rule-trigger descriptions are separate from the model prediction and are not formal feature-attribution explanations.
- **Human review required:** this prototype must not be the sole basis for real financial decisions.

A production-grade system would require representative and lawfully sourced data, independent validation, threshold calibration, false-positive analysis, privacy and security controls, persistent audit trails, model monitoring, drift detection and an accountable review process.

## ✦ Roadmap

- [ ] Add automated tests for input validation and scoring.
- [ ] Add persistent transaction history and durable case management.
- [ ] Add analyst authentication, roles and audit trails.
- [ ] Validate thresholds using representative, appropriately governed data.
- [ ] Add formal explainability (for example, SHAP) and model monitoring.
- [ ] Add model versioning and drift checks.
- [ ] Publish a verified demo link after deployment checks.

## ✦ Author

**Prakriti Jain** · [GitHub @prakriti-02](https://github.com/prakriti-02)

[Project repository](https://github.com/prakriti-02/ai-risk-manager)

---

<div align="center">

**Detect the signal. Explain the risk. Keep the decision accountable.**

<sub>Built as a defensive AI/ML prototype for payment-risk screening.</sub>

</div>
