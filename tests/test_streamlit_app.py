from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_streamlit_app_answers(monkeypatch):
    monkeypatch.setenv("EMBEDDER", "tfidf")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    at.text_input[0].input("How long does a domain transfer take?").run()
    assert not at.exception
    assert "5 to 7 days" in at.success[0].value
