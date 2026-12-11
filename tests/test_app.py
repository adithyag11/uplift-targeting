"""Headless smoke tests of the Streamlit pages (need the pipeline artifacts)."""

import pytest

from uplift_targeting import config

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

needs_artifacts = pytest.mark.skipif(
    not (config.ARTIFACTS / "summary.json").exists()
    or not (config.MODELS_DIR / "final_models.joblib").exists(),
    reason="run `python run_pipeline.py` first",
)
PAGES = ["overview", "models", "simulator", "lookup"]


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(config.ROOT / "app_pages" / f"{page}.py"), default_timeout=60)
    return at.run()


@needs_artifacts
@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = _run(page)
    assert not at.exception, at.exception
    assert at.title


@needs_artifacts
def test_simulator_responds_to_inputs():
    at = _run("simulator")
    before = at.metric[1].value
    at.slider(key="discount").set_value(0.0).run()
    assert not at.exception
    assert at.metric[1].value != before  # profit changes when the discount changes


@needs_artifacts
def test_inr_display():
    at = _run("simulator")
    at.radio(key="currency").set_value("INR (₹)").run()
    assert not at.exception
    assert "₹" in at.metric[1].value
