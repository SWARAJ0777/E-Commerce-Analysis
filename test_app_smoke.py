"""Headless smoke test: execute the full Streamlit app with the bundled sample.

This catches import errors, API misuse and rendering crashes without opening a
browser. It is skipped automatically when the sample CSV is absent (for example
in a fresh clone that did not generate it).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_FILE = PROJECT_ROOT / "data" / "sample" / "sample_online_retail.csv"

pytestmark = pytest.mark.skipif(
    not SAMPLE_FILE.exists(),
    reason="Bundled sample dataset is missing; run scripts/make_sample_data.py first.",
)


def test_app_renders_without_exceptions() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180)
    app.run()

    assert not app.exception, [exc.value for exc in app.exception]
    assert len(app.tabs) == 8
    tab_labels = [tab.label for tab in app.tabs]
    assert tab_labels[0] == "Executive Overview"
    assert "Dataset & Data Quality" in tab_labels

    # Five primary KPIs on the executive tab.
    metric_labels = [metric.label for metric in app.metric]
    assert "Gross Revenue" in metric_labels
    assert "Net Revenue" in metric_labels
    assert "Completed Orders" in metric_labels
