# Architecture

```mermaid
flowchart TD
    A[Transaction Input] --> B[Feature Extraction]
    B --> C[Random Forest Risk Model]
    B --> D[Transparent Risk Rules]
    C --> E[Risk Probability]
    E --> F[0-100 Risk Score]
    D --> G[Human-readable Reasons]
    F --> H[Risk Band]
    H --> I[Bounded Recommendation]
    G --> J[Reviewer Explanation]
    I --> K[Dashboard]
    J --> K
```

## Safety boundary

The system only recommends a bounded response:
- Low → allow and monitor
- Medium → step-up verification
- High → manual review

It does not execute payments or perform offensive actions.
