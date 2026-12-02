"""Command-line batch pipeline for the e-commerce analytics project.

Example::

    python run_pipeline.py "data/raw/Online Retail.xlsx"
    python run_pipeline.py --raw data/raw/Online_Retail.csv --no-db

Produces:
    * data/processed/cleaned_transactions.csv
    * data/processed/returns_transactions.csv
    * data/processed/cancelled_invoices.csv
    * reports/ecommerce_analytics.db   (unless --no-db)
    * reports/pipeline_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR, REPORTS_DIR, ensure_directories  # noqa: E402
from src.customer_segmentation import compute_rfm, score_and_segment_rfm  # noqa: E402
from src.data_processing import (  # noqa: E402
    DatasetValidationError,
    clean_transactions,
    load_raw_dataset,
    save_processed_data,
)
from src.database import load_data_to_db  # noqa: E402


def find_default_source() -> Path:
    candidates = [
        path
        for path in sorted(RAW_DIR.glob("*"))
        if path.suffix.lower() in {".csv", ".xlsx", ".xls"} and not path.name.startswith(".")
    ]
    if not candidates:
        raise SystemExit(
            f"No dataset found. Put a CSV/XLSX file in '{RAW_DIR}' or pass a path on the command line."
        )
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, segment and index a sales dataset.")
    parser.add_argument("source", nargs="?", type=Path, default=None, help="CSV/XLSX/XLS file to process")
    parser.add_argument("--no-db", action="store_true", help="Skip writing the SQLite cache")
    parser.add_argument("--no-csv", action="store_true", help="Skip writing processed CSV files")
    args = parser.parse_args()

    ensure_directories()
    source = args.source or find_default_source()

    try:
        raw_df, source_name = load_raw_dataset(source)
    except DatasetValidationError as exc:
        raise SystemExit(f"Validation error: {exc}") from exc

    print(f"Loaded  : {source_name} ({len(raw_df):,} raw rows)")

    clean_df, returns_df, cancelled_df, report = clean_transactions(raw_df)
    rfm_df = score_and_segment_rfm(compute_rfm(clean_df))
    print(f"Cleaned : {len(clean_df):,} completed rows | {len(returns_df):,} return rows")
    print(f"Revenue : gross {report['gross_revenue']:,.2f} | returned {report['returned_value']:,.2f} "
          f"| net {report['net_revenue']:,.2f}")
    print(f"RFM     : {len(rfm_df):,} identified customers")

    outputs: dict[str, str] = {}
    if not args.no_csv:
        paths = save_processed_data(clean_df, returns_df, cancelled_df, PROCESSED_DIR)
        outputs.update({key: str(value) for key, value in paths.items()})
        print(f"CSV     : {PROCESSED_DIR}")

    if not args.no_db:
        counts = load_data_to_db(DB_PATH, clean_df, returns_df, rfm_df)
        outputs["database"] = str(DB_PATH)
        print(f"SQLite  : {counts} -> {DB_PATH}")

    summary = {
        "source": source_name,
        "cleaning_report": report,
        "segment_summary": (
            rfm_df.groupby("Segment").size().to_dict() if not rfm_df.empty else {}
        ),
        "outputs": outputs,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS_DIR / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Summary : {summary_path}")


if __name__ == "__main__":
    main()
