"""Central project paths and dashboard-level settings.

Everything is derived from the repository root so the app behaves the same
whether it is launched from the project folder or from anywhere else
(``streamlit run app.py``, ``python -m streamlit run app.py``, ...).
"""

from __future__ import annotations

from pathlib import Path

# src/config.py -> src -> project root
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SAMPLE_DIR: Path = DATA_DIR / "sample"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DB_PATH: Path = REPORTS_DIR / "ecommerce_analytics.db"

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".csv", ".xlsx", ".xls")

#: Hard ceiling for user uploads (Streamlit also enforces `server.maxUploadSize`).
MAX_UPLOAD_MB: int = 200

#: Brand-consistent colours reused by the charts.
PRIMARY_COLOR: str = "#2563eb"
ACCENT_COLOR: str = "#16a34a"
DANGER_COLOR: str = "#dc2626"


def ensure_directories() -> None:
    """Create every runtime directory (idempotent)."""
    for directory in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
