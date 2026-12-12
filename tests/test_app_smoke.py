from pathlib import Path

from streamlit.testing.v1 import AppTest

def test_all_workspace_pages_render_without_exceptions():
    pages = [
        "Overview",
        "Fraud Analysis",
        "Transaction Explorer",
        "Case Review",
        "Batch Screening",
        "Model Lab",
        "AI Investigation Assistant",
        "IoT Signal Lab",
        "Audit & History",
        "System Architecture",
    ]
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception, [e.message for e in app.exception]
    for page in pages[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {[e.message for e in app.exception]}"
