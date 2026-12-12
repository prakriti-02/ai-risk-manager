# SENTINEL AI — System Architecture

Sentinel AI is a Streamlit prototype with three connected analyst workflows.

```mermaid
flowchart TB
    subgraph Transaction_Intelligence
      A[Single Transaction / CSV] --> B[Validation & Feature Engineering]
      B --> C[Random Forest Classifier]
      B --> D[Transparent Rule Checks]
      C --> E[Risk Probability]
      D --> F[Readable Risk Signals]
      E --> G[Risk Band & Suggested Review]
      F --> G
      G --> H[Human Case Review]
      H --> I[(SQLite Assessment & Notes)]
    end

    subgraph Investigation_Copilot
      J[Analyst Question] --> K[TF-IDF Retriever]
      L[Local Markdown Fraud Playbook] --> K
      K --> M[Retrieved Context]
      M --> N{API key supplied?}
      N -->|Yes| O[Optional OpenAI LLM]
      N -->|No| P[Local Retrieval Response]
      O --> Q[Analyst Guidance with Source Markers]
      P --> Q
    end

    subgraph Device_Anomaly_Lab
      R[Synthetic Device Telemetry] --> S[Isolation Forest]
      S --> T[Anomaly Flags]
      T --> H
    end
```

## Component responsibilities

| Component | Implementation | Boundary |
|---|---|---|
| Transaction model | scikit-learn Random Forest, 7 features | Trained on generated synthetic labels |
| Risk signals | Explicit Python threshold rules | Signals are not causal explanations or SHAP values |
| RAG | TF-IDF + cosine similarity over `knowledge_base/fraud_playbook.md` | Local retrieval, not a hosted vector database |
| LLM copilot | Optional OpenAI Chat Completions | Requires a user-provided API key; can fall back to local retrieval |
| IoT lab | Synthetic telemetry + Isolation Forest | No physical devices or live sensor integration |
| Audit history | SQLite assessments and analyst notes | Local file; cloud durability requires persistent storage |
| Interface | Streamlit + Plotly | Responsive dark analyst workspace |

## Risk review flow

- **LOW (0–39.9):** illustrative “allow and monitor” suggestion.
- **MEDIUM (40–69.9):** illustrative “step-up verification” suggestion.
- **HIGH (70–100):** illustrative “manual review” suggestion.

These bands and recommendations are demonstration settings, not production policy.

## Responsible-use boundary

- Synthetic transaction records and simulated telemetry only.
- No Razorpay, bank, payment-gateway, production-device, or external fraud-database connection.
- No automated payment authorization, rejection, hold, or blocking.
- Human analysts remain responsible for decisions.
- Do not enter real customer secrets or sensitive payment credentials.
