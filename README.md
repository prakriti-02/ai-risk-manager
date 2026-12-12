<!-- AI Risk Manager | GitHub README -->

<div align="center">

# 🛡️ AI RISK MANAGER
### Explainable AI for Defensive Payment-Risk Screening

**Detect suspicious patterns. Understand the signals. Recommend safer next steps.**

<p>
  <img src="https://img.shields.io/badge/AI-TRANSACTION%20RISK-00C896?style=for-the-badge&logo=shield&logoColor=white" alt="AI transaction risk"/>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/ML-RANDOM%20FOREST-1769AA?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Random Forest"/>
  <img src="https://img.shields.io/badge/UI-STREAMLIT-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
</p>

[🚀 Quick Start](#-run-locally) · [🏗️ Architecture](#-system-architecture) · [🧠 Model](#-risk-assessment-flow) · [🎬 Demo Scenarios](#-try-the-demo-scenarios) · [🛣️ Roadmap](#-what-is-next)

</div>

---

## 💡 The Problem

Payment platforms need to identify suspicious activity quickly — without treating every unusual transaction as fraud. A useful risk-screening tool should provide more than a red warning: it should estimate risk, explain the signals behind it, and suggest a proportionate next step.

## ✨ The Solution

**AI Risk Manager** is a defensive transaction-screening prototype built with Python, Streamlit and a Random Forest classifier. It takes transaction and account-behaviour signals, estimates a risk probability, converts it into a 0–100 score, and presents an explainable recommendation.

### What it currently does

- Scores individual transactions using seven input features.
- Provides a dark fintech-style command center with an interactive risk gauge and screening history.
- Includes an interactive, rotatable 3D system architecture built with Plotly.
- Supports CSV batch screening, a downloadable template and downloadable scored results.
- Visualizes risk-band distribution, confusion matrix and Random Forest feature importance.
- Shows transparent rule-based risk signals and a bounded next step: allow and monitor, step-up verification, or manual review.
- Reports precision, recall and F1 on a held-out synthetic test split.

<details>
<summary><strong>🔎 View the seven transaction signals</strong></summary>

| Feature | What it represents |
|---|---|
| Transaction amount | Payment value in ₹ |
| Transaction velocity | Number of transactions in the last 10 minutes |
| Failed attempts | Failed payment attempts |
| Account age | Account age in days |
| Device changes | Device changes in the last 24 hours |
| International | Whether the transaction is international |
| New device | Whether the device is new for the account |

</details>

## 🏗️ System Architecture

```mermaid
flowchart TB
    A["💳 Transaction details"] --> B["Feature preparation"]
    B --> C["Random Forest classifier"]
    B --> D["Transparent risk rules"]
    C --> E["Risk probability"]
    E --> F["Risk score · 0–100"]
    D --> G["Human-readable signals"]
    F --> H["LOW / MEDIUM / HIGH"]
    G --> I["Reviewer explanation"]
    H --> J["Bounded recommendation"]
    I --> K["🖥️ Streamlit risk dashboard"]
    J --> K
    style A fill:#123b35,color:#fff,stroke:#00c896
    style C fill:#163b60,color:#fff,stroke:#38bdf8
    style K fill:#123b35,color:#fff,stroke:#00c896
```

### Decision flow

```mermaid
flowchart TD
    A["Enter transaction details"] --> B["Generate model risk probability"]
    B --> C["Convert probability to score"]
    C --> D{"Risk score"}
    D -->|"Below 40"| E["LOW"]
    D -->|"40 to below 70"| F["MEDIUM"]
    D -->|"70 or above"| G["HIGH"]
    E --> H["Allow and monitor"]
    F --> I["Step-up verification"]
    G --> J["Hold for manual review"]
    H --> K["Show score + reasons"]
    I --> K
    J --> K
```

## 🧠 Risk Assessment Flow

| Stage | Current implementation |
|---|---|
| Training data | 5,000 generated synthetic transactions |
| Split | 75% train / 25% test, stratified |
| Model | RandomForestClassifier |
| Estimators | 180 trees |
| Maximum depth | 9 |
| Class weighting | Balanced |
| Risk score | Predicted risk probability × 100 |
| Thresholds | Low < 40 · Medium 40–69.9 · High ≥ 70 |
| Evaluation | Precision, recall, F1 and confusion matrix |

The app uses a fixed random seed for reproducibility. The training labels are generated from simulated risk signals; they are not labels from real Razorpay transactions. The amount explanation threshold is derived from the same synthetic training distribution used to generate the training labels.

## 🎬 Try the Demo Scenarios

The repository includes two sample scenarios in [sample_demo.txt](sample_demo.txt). Enter the values in the Streamlit sidebar and select **Assess Risk**.

<details>
<summary><strong>🟢 Scenario 1 — Low-risk example</strong></summary>

| Input | Value |
|---|---:|
| Amount | ₹1,500 |
| Transactions in last 10 min | 1 |
| Failed attempts | 0 |
| Account age | 365 days |
| Device changes | 0 |
| International | No |
| New device | No |

</details>

<details>
<summary><strong>🟠 Scenario 2 — Higher-risk example</strong></summary>

| Input | Value |
|---|---:|
| Amount | ₹25,000 |
| Transactions in last 10 min | 8 |
| Failed attempts | 4 |
| Account age | 7 days |
| Device changes | 3 |
| International | Yes |
| New device | Yes |

</details>

*The exact score depends on the trained model output. The scenarios are examples to explore the interface, not guaranteed fixed outcomes.*

## 📊 Model Evaluation

The app calculates **precision, recall and F1 score** on a held-out synthetic test set and displays the results alongside a confusion matrix and Random Forest feature-importance chart. The dashboard also includes a session-only screening history and a CSV batch-analysis workflow.

> No benchmark accuracy is claimed in this README. Run the application to view the actual metrics produced by the current training run. Synthetic-data performance should not be interpreted as real-world fraud-detection performance.

## 🖥️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/prakriti-02/ai-risk-manager.git
cd ai-risk-manager
```

### 2. Create and activate a virtual environment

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

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

Streamlit will provide a local URL (usually `http://localhost:8501`) to open the app in your browser.

## 🗂️ Repository Structure

```text
ai-risk-manager/
├── app.py             # Streamlit interface, synthetic data, model & scoring
├── architecture.md    # Architecture and safety boundary
├── pitch_script.md    # Five-minute buildathon presentation script
├── sample_demo.txt    # Low-risk and higher-risk example inputs
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
```

## 🛡️ Safety & Limitations

- This is a **buildathon prototype**, not a production fraud engine.
- The model is trained on synthetic data, not real payment history.
- The app recommends actions; it does not execute, block, or process payments.
- Risk explanations are generated by transparent threshold rules alongside the model score. They are not formal feature-attribution explanations of the Random Forest.
- A production deployment would need validated data, threshold calibration, false-positive analysis, drift monitoring, privacy controls, audit trails and a human-review process.

## 🛣️ What Is Next

- [ ] Deploy the Streamlit application and add a verified live demo link.
- [ ] Persist transaction history and add reviewer authentication / audit trails.
- [ ] Add unit tests, model versioning and monitoring.
- [ ] Add SHAP-based explanations and validate thresholds on representative data.
- [ ] Evaluate on appropriately anonymized, representative transaction data.
- [ ] Add reviewer workflow, audit logs and monitoring before any production use.

## 🧰 Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/Plotly-3D%20Visuals-3F4F75?style=flat-square&logo=plotly&logoColor=white"/>
</p>

## 👩‍💻 Author

**Prakriti Jain**

- GitHub: [@prakriti-02](https://github.com/prakriti-02)
- Repository: [ai-risk-manager](https://github.com/prakriti-02/ai-risk-manager)

---

<div align="center">

**Detect risk. Explain the signal. Keep decisions accountable.**

<sub>Built as a defensive AI/ML prototype for payment-risk screening.</sub>

</div>
