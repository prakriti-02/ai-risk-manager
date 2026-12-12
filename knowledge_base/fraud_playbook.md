# Sentinel AI — Defensive Fraud Operations Knowledge Base

This is a small, curated demonstration corpus used by the local TF-IDF retriever.

## Review principles
- A model score is a prioritisation signal, not proof of fraud.
- A new device, international location, young account, or high amount is not independently proof of abuse.
- Correlate signals with account history and authenticated context.
- Document analyst decisions and monitor false positives and false negatives.

## Common patterns
- High transaction velocity may indicate automation, account takeover, card testing, or legitimate bursts.
- Repeated failed payment attempts may indicate misuse or ordinary payment failures.
- Device changes and unusual telemetry require context and must not be used as standalone grounds for adverse action.

## Model operations
- Track precision, recall, calibration, false-positive rates, data drift, and concept drift.
- Revalidate models and thresholds using representative, governed data before production use.
- Protect customer information, minimize telemetry collection, and maintain audit trails.

## Prototype boundary
- Sentinel AI uses synthetic transaction data and simulated IoT telemetry.
- The demo does not connect to a payment gateway, production device fleet, or external fraud database.
- The RAG assistant retrieves this local corpus. An LLM call is optional and requires a user-supplied API key.
- Human analysts remain responsible for decisions.
