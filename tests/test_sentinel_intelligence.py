import tempfile
from pathlib import Path
import sentinel_intelligence as si

def test_rag_returns_relevant_context():
    docs = si.retrieve_context("What should I do about repeated failed payment attempts?")
    assert docs
    assert any("failure" in d["title"].lower() or "payment" in d["text"].lower() for d in docs)

def test_iot_simulation_has_anomaly_labels():
    df = si.simulate_iot_telemetry(100)
    assert len(df) == 100
    assert {"device_id", "anomaly", "status"}.issubset(df.columns)
    assert df["anomaly"].any()

def test_database_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "DB_PATH", tmp_path / "test.db")
    record = {"amount": 100, "velocity": 1, "failed_attempts": 0, "account_age_days": 30,
              "device_changes": 0, "international": 0, "new_device": 0,
              "risk_score": 12.5, "risk_level": "LOW", "recommended_action": "Allow and monitor",
              "risk_signals": "No configured rule-based signals"}
    si.save_assessment(record)
    saved = si.recent_assessments(1)[0]
    assert saved["risk_level"] == "LOW"
    assert saved["case_id"].startswith("TXN-")

def test_playbook_is_loaded_from_repository():
    docs = si.load_knowledge()
    assert docs
    assert any("Review principles" in d["title"] for d in docs)

def test_analyst_note_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "DB_PATH", tmp_path / "nested" / "audit.db")
    si.save_note("TXN-000001", "Monitor", "Reviewed synthetic case")
    notes = si.recent_notes(1)
    assert len(notes) == 1
    assert notes.iloc[0]["case_id"] == "TXN-000001"

def test_rag_top_k_is_bounded_by_loaded_playbook():
    docs = si.retrieve_context("human review", top_k=100)
    assert len(docs) <= len(si.load_knowledge())

def test_assistant_rejects_empty_and_oversized_questions():
    empty, empty_sources, empty_mode = si.generate_assistant_response("   ")
    long, long_sources, long_mode = si.generate_assistant_response("x" * 1201)
    assert "enter a question" in empty.lower()
    assert empty_mode == "local-rag"
    assert "1,200" in long
    assert long_mode == "input-validation"
    assert empty_sources == [] and long_sources == []

def test_analyst_note_length_is_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "DB_PATH", tmp_path / "audit.db")
    try:
        si.save_note("TXN-000001", "Monitor", "x" * 4001)
    except ValueError as exc:
        assert "4,000" in str(exc)
    else:
        raise AssertionError("Oversized analyst note should be rejected")
