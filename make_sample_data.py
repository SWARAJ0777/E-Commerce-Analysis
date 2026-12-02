"""Create a small, fast sample dataset from the raw UCI Online Retail file.

Usage::

    python scripts/make_sample_data.py
    python scripts/make_sample_data.py --rows 20000 --source "data/raw/Online Retail.xlsx"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DIR, SAMPLE_DIR  # noqa: E402
from src.data_processing import load_raw_dataset  # noqa: E402


def find_raw_file() -> Path:
    candidates = [
        path
        for path in sorted(RAW_DIR.glob("*"))
        if path.suffix.lower() in {".xlsx", ".xls", ".csv"} and not path.name.startswith(".")
    ]
    if not candidates:
        raise SystemExit(
            f"No dataset found in {RAW_DIR}. Place the Online Retail file there first "
            "(or pass --source)."
        )
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/sample/sample_online_retail.csv")
    parser.add_argument("--source", type=Path, default=None, help="Raw dataset path")
    parser.add_argument("--rows", type=int, default=8000, help="Number of rows to keep")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    source = args.source or find_raw_file()
    raw_df, name = load_raw_dataset(source)
    rows = max(100, min(args.rows, len(raw_df)))

    sample = raw_df.sample(n=rows, random_state=args.seed).sort_values("InvoiceDate").reset_index(drop=True)

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    destination = SAMPLE_DIR / "sample_online_retail.csv"
    sample.to_csv(destination, index=False)

    print(f"Source : {name} ({len(raw_df):,} rows)")
    print(f"Sample : {rows:,} rows -> {destination}")


if __name__ == "__main__":
    main()
