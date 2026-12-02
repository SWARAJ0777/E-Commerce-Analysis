"""E-Commerce Sales & Revenue Analytics - self-contained Streamlit dashboard.

This single-file build has no local package imports, so it runs on Streamlit
Community Cloud regardless of how sys.path is configured.

Run locally with::

    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import sys
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator, Union

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ===========================================================================
# Configuration (formerly src/config.py)
# ===========================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SAMPLE_DIR: Path = DATA_DIR / "sample"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DB_PATH: Path = REPORTS_DIR / "ecommerce_analytics.db"

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".csv", ".xlsx", ".xls")
MAX_UPLOAD_MB: int = 200
PRIMARY_COLOR: str = "#2563eb"
ACCENT_COLOR: str = "#16a34a"
DANGER_COLOR: str = "#dc2626"


def ensure_directories() -> None:
    """Create every runtime directory (idempotent)."""
    for directory in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Data processing (formerly src/data_processing.py)
# ===========================================================================
REQUIRED_COLUMNS: list[str] = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

NUMERIC_COLUMNS: list[str] = ["Quantity", "UnitPrice"]
DATE_COLUMNS: list[str] = ["InvoiceDate"]

NON_PRODUCT_STOCK_CODES: set[str] = {
    "POST",
    "D",
    "M",
    "BANK CHARGES",
    "PADS",
    "DOT",
    "CRUK",
    "S",
    "B",
}

#: Friendly aliases so uploaded files from other systems still load.
#: Keys are lower-case with every non-alphanumeric character removed.
COLUMN_ALIASES: dict[str, str] = {
    # InvoiceNo
    "invoiceno": "InvoiceNo",
    "invoice": "InvoiceNo",
    "invoicenumber": "InvoiceNo",
    "invoicenumberid": "InvoiceNo",
    "orderid": "InvoiceNo",
    "orderno": "InvoiceNo",
    "ordernumber": "InvoiceNo",
    "transactionid": "InvoiceNo",
    # StockCode
    "stockcode": "StockCode",
    "sku": "StockCode",
    "productcode": "StockCode",
    "itemcode": "StockCode",
    # Description
    "description": "Description",
    "product": "Description",
    "productname": "Description",
    "item": "Description",
    "itemdescription": "Description",
    # Quantity
    "quantity": "Quantity",
    "qty": "Quantity",
    "units": "Quantity",
    "unitssold": "Quantity",
    # InvoiceDate
    "invoicedate": "InvoiceDate",
    "orderdate": "InvoiceDate",
    "date": "InvoiceDate",
    "transactiondate": "InvoiceDate",
    # UnitPrice
    "unitprice": "UnitPrice",
    "price": "UnitPrice",
    "itemprice": "UnitPrice",
    "saleprice": "UnitPrice",
    # CustomerID
    "customerid": "CustomerID",
    "customer": "CustomerID",
    "customerno": "CustomerID",
    "customerkey": "CustomerID",
    # Country
    "country": "Country",
    "region": "Country",
    "market": "Country",
}

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".csv", ".xlsx", ".xls")

#: Tried in order; latin-1 never fails, so it is the final safety net.
CSV_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "cp1252", "latin-1")


class DatasetValidationError(ValueError):
    """Raised when an input file or DataFrame fails validation checks."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalise_key(name: Any) -> str:
    """`"Unit Price"` / `"unit_price"` -> `"unitprice"`."""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map column names case-insensitively (and with common aliases) to canonical names.

    Columns that are not recognised are kept with their original (stripped)
    name so the caller can still preview them. If two source columns map to the
    same canonical name, the first one wins.
    """
    renamed: dict[Any, str] = {}
    for column in df.columns:
        canonical = COLUMN_ALIASES.get(_normalise_key(column))
        renamed[column] = canonical or str(column).strip()

    out = df.rename(columns=renamed)
    out = out.loc[:, ~out.columns.duplicated()].copy()
    return out


def _normalise_identifier(series: pd.Series, fallback: str = "UNKNOWN") -> pd.Series:
    """Convert numeric/object identifiers to clean strings without `.0` suffixes."""

    def _convert(value: Any) -> str:
        if pd.isna(value):
            return fallback
        text = str(value).strip()
        if text == "" or text.lower() in {"nan", "none", "<na>", "null"}:
            return fallback
        # Excel floats arrive as 12345.0 -> 12345
        if re.fullmatch(r"-?\d+\.0", text):
            text = text[:-2]
        return text

    return series.map(_convert)


def _seek_start(source: Any) -> None:
    if hasattr(source, "seek"):
        try:
            source.seek(0)
        except (OSError, ValueError):
            pass


def _read_csv(source: Any) -> pd.DataFrame:
    """Read CSV with encoding fallback and automatic delimiter detection."""
    last_error: Exception | None = None

    for encoding in CSV_ENCODINGS:
        _seek_start(source)
        try:
            df = pd.read_csv(
                source,
                encoding=encoding,
                dtype={"InvoiceNo": str, "StockCode": str},
                low_memory=False,
            )
        except UnicodeDecodeError as exc:  # try the next encoding
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError("The uploaded CSV file is empty.") from exc
        except Exception as exc:  # malformed file, not an encoding problem
            raise DatasetValidationError(f"Unable to parse the CSV file: {exc}") from exc

        # Single column usually means a semicolon/tab separated export.
        if df.shape[1] == 1:
            _seek_start(source)
            try:
                sniffed = pd.read_csv(
                    source,
                    encoding=encoding,
                    sep=None,
                    engine="python",
                    dtype={"InvoiceNo": str, "StockCode": str},
                )
                if sniffed.shape[1] > df.shape[1]:
                    df = sniffed
            except Exception:  # keep the comma-parsed frame
                pass
        return df

    raise DatasetValidationError(f"Could not decode the CSV file: {last_error}")


def _read_excel(source: Any, suffix: str) -> pd.DataFrame:
    engine = "openpyxl" if suffix == ".xlsx" else "xlrd"
    try:
        return pd.read_excel(
            source,
            engine=engine,
            dtype={"InvoiceNo": str, "StockCode": str},
        )
    except Exception as exc:
        raise DatasetValidationError(
            f"Unable to read the Excel file ({suffix}). It may be corrupted, "
            f"password-protected, or saved in an unsupported format: {exc}"
        ) from exc


def _read_any(source: Any, suffix: str) -> pd.DataFrame:
    if suffix == ".csv":
        return _read_csv(source)
    if suffix in {".xlsx", ".xls"}:
        return _read_excel(source, suffix)
    raise DatasetValidationError(
        f"Unsupported file format '{suffix}'. Please upload a .csv, .xlsx, or .xls file."
    )


def _validate_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        found = ", ".join(str(c) for c in df.columns) or "(no columns detected)"
        raise DatasetValidationError(
            f"Missing required column(s): {', '.join(missing)}.\n\n"
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}.\n\n"
            f"Columns found: {found}."
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_raw_dataset(
    source: Union[str, Path, BinaryIO, BytesIO, Any],
    filename: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load a raw dataset from a file path or an uploaded file-like object.

    Args:
        source: A path to a ``.csv``/``.xlsx``/``.xls`` file, or a file-like
            object (for example ``streamlit.UploadedFile`` or ``BytesIO``).
        filename: Original filename; required for file-like objects that do not
            expose a usable ``.name`` attribute.

    Returns:
        ``(dataframe, source_name)``. Raw values are preserved — cleaning is a
        separate, explicit step.
    """
    if source is None:
        raise DatasetValidationError("No dataset source was provided.")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise DatasetValidationError(f"Dataset file not found: {path}")
        resolved_name = path.name
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise DatasetValidationError(
                f"Unsupported file format '{suffix}' for '{resolved_name}'. "
                "Please use .csv, .xlsx, or .xls."
            )
        df = _read_any(path, suffix)
    else:
        resolved_name = filename or getattr(source, "name", None) or "uploaded_dataset"
        suffix = Path(str(resolved_name)).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise DatasetValidationError(
                f"Unsupported file format '{suffix}' for '{resolved_name}'. "
                "Please use .csv, .xlsx, or .xls."
            )
        _seek_start(source)
        try:
            raw_bytes = source.read() if hasattr(source, "read") else bytes(source)
        except Exception as exc:
            raise DatasetValidationError(f"Could not read '{resolved_name}': {exc}") from exc
        if not raw_bytes:
            raise DatasetValidationError(f"The uploaded file '{resolved_name}' is empty.")
        buffer = BytesIO(raw_bytes)
        df = _read_any(buffer, suffix)

    if df is None or df.empty:
        raise DatasetValidationError(f"Dataset '{resolved_name}' contains zero rows.")

    df = _standardise_columns(df)
    _validate_columns(df)
    return df.copy(), str(resolved_name)


def clean_transactions(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean raw transactional records without double-counting returns.

    Returns:
        ``(clean_df, returns_and_cancels_df, cancelled_only_df, summary_report)``

    Revenue definitions:
        * **Gross Revenue** — ``sum(Quantity * UnitPrice)`` over completed sales
          (positive quantity, positive price, not cancelled).
        * **Returned Value** — ``sum(abs(LineTotal))`` over return/cancellation
          lines whose line total is negative.
        * **Net Revenue** — Gross Revenue − Returned Value.
    """
    if raw_df is None or raw_df.empty:
        raise DatasetValidationError("Cannot clean an empty dataset.")

    df = _standardise_columns(raw_df.copy())
    _validate_columns(df)

    initial_rows = len(df)

    # 1. Exact duplicates -------------------------------------------------
    df = df.drop_duplicates().copy()
    duplicate_rows_removed = initial_rows - len(df)

    # 2. Normalise identifiers and text -----------------------------------
    df["InvoiceNo"] = _normalise_identifier(df["InvoiceNo"])
    df["StockCode"] = _normalise_identifier(df["StockCode"]).str.upper()

    for column, fallback in (("Description", "Unknown Product"), ("Country", "Unspecified")):
        df[column] = (
            df[column]
            .where(df[column].notna(), fallback)
            .astype(str)
            .str.strip()
            .replace({"": fallback, "nan": fallback, "None": fallback})
        )

    # 3. Dates and numeric measures ---------------------------------------
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    invalid_date_rows = int(df["InvoiceDate"].isna().sum())
    df = df[df["InvoiceDate"].notna()].copy()

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    non_numeric_rows = int((df["Quantity"].isna() | df["UnitPrice"].isna()).sum())
    df = df[df["Quantity"].notna() & df["UnitPrice"].notna()].copy()

    # 4. Customer flags (never drop anonymous transactions) ---------------
    raw_customer = df["CustomerID"]
    df["has_customer_id"] = raw_customer.notna() & ~raw_customer.astype(str).str.strip().str.lower().isin(
        {"", "nan", "none", "<na>", "null", "guest"}
    )
    df["CustomerID"] = _normalise_identifier(raw_customer, fallback="GUEST")
    df.loc[~df["has_customer_id"], "CustomerID"] = "GUEST"

    # 5. Returns and cancellations ---------------------------------------
    is_cancelled = df["InvoiceNo"].str.upper().str.startswith("C", na=False)
    is_negative_qty = df["Quantity"] < 0
    is_return_or_cancel = is_cancelled | is_negative_qty

    df["LineTotal"] = df["Quantity"] * df["UnitPrice"]
    df["is_cancelled_invoice"] = is_cancelled
    df["is_return_transaction"] = is_return_or_cancel

    returns_df = df[is_return_or_cancel].copy()
    # Only negative lines actually reduce revenue; a "C" invoice with a
    # positive quantity must not be treated as money coming back in.
    returns_df["ReturnAmount"] = returns_df["LineTotal"].clip(upper=0).abs()
    cancelled_df = returns_df[returns_df["is_cancelled_invoice"]].copy()

    # 6. Completed sales --------------------------------------------------
    completed = df[~is_return_or_cancel].copy()
    invalid_price_rows = int((completed["UnitPrice"] <= 0).sum())
    zero_qty_rows = int((completed["Quantity"] <= 0).sum())

    clean_df = completed[(completed["Quantity"] > 0) & (completed["UnitPrice"] > 0)].copy()
    clean_df["is_non_merchandise"] = clean_df["StockCode"].isin(NON_PRODUCT_STOCK_CODES)

    # Informational outlier flag; valid sales are never silently dropped.
    if len(clean_df) >= 4:
        q1 = float(clean_df["LineTotal"].quantile(0.25))
        q3 = float(clean_df["LineTotal"].quantile(0.75))
        upper_fence = q3 + 3.0 * (q3 - q1)
        clean_df["is_high_value_outlier"] = clean_df["LineTotal"] > upper_fence
    else:
        clean_df["is_high_value_outlier"] = False

    clean_df["InvoiceDateOnly"] = clean_df["InvoiceDate"].dt.date
    clean_df["YearMonth"] = clean_df["InvoiceDate"].dt.to_period("M").astype(str)
    clean_df["Year"] = clean_df["InvoiceDate"].dt.year.astype(int)

    # 7. Revenue reconciliation -------------------------------------------
    gross_revenue = float(clean_df["LineTotal"].sum())
    returned_value = (
        float(returns_df.loc[returns_df["LineTotal"] < 0, "LineTotal"].abs().sum())
        if not returns_df.empty
        else 0.0
    )

    summary_report: dict[str, Any] = {
        "initial_rows": int(initial_rows),
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "invalid_date_rows_removed": int(invalid_date_rows),
        "non_numeric_qty_price_removed": int(non_numeric_rows),
        "return_or_cancel_rows": int(len(returns_df)),
        "cancelled_invoice_rows": int(len(cancelled_df)),
        "unique_cancelled_invoices": int(cancelled_df["InvoiceNo"].nunique()) if not cancelled_df.empty else 0,
        "invalid_price_rows_excluded": int(invalid_price_rows),
        "zero_qty_rows_excluded": int(zero_qty_rows),
        "clean_rows": int(len(clean_df)),
        "clean_invoices": int(clean_df["InvoiceNo"].nunique()),
        "guest_transactions_in_clean": int((~clean_df["has_customer_id"]).sum()),
        "outlier_rows_flagged": int(clean_df["is_high_value_outlier"].sum()),
        "date_min": clean_df["InvoiceDate"].min().isoformat() if not clean_df.empty else None,
        "date_max": clean_df["InvoiceDate"].max().isoformat() if not clean_df.empty else None,
        "gross_revenue": round(gross_revenue, 2),
        "returned_value": round(returned_value, 2),
        "net_revenue": round(gross_revenue - returned_value, 2),
    }

    return (
        clean_df.reset_index(drop=True),
        returns_df.reset_index(drop=True),
        cancelled_df.reset_index(drop=True),
        summary_report,
    )


def build_data_quality_report(raw_df: pd.DataFrame, summary_report: dict[str, Any]) -> pd.DataFrame:
    """Per-column quality table (dtype, nulls, unique values) for the dashboard."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["Column", "Non-Null", "Missing", "Missing %", "Unique", "Sample"])

    total = len(raw_df)
    rows: list[dict[str, Any]] = []
    for column in raw_df.columns:
        series = raw_df[column]
        missing = int(series.isna().sum())
        sample_values = series.dropna().astype(str).head(3).tolist()
        rows.append(
            {
                "Column": str(column),
                "Non-Null": int(total - missing),
                "Missing": missing,
                "Missing %": round(missing / total * 100.0, 2) if total else 0.0,
                "Unique": int(series.nunique(dropna=True)),
                "Sample": ", ".join(sample_values)[:80],
            }
        )
    return pd.DataFrame(rows)


def save_processed_data(
    clean_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    cancelled_df: pd.DataFrame,
    processed_dir: Union[str, Path],
) -> dict[str, Path]:
    """Persist cleaned, returns and cancellation tables as CSV files."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "cleaned_transactions": out_dir / "cleaned_transactions.csv",
        "returns_transactions": out_dir / "returns_transactions.csv",
        "cancelled_invoices": out_dir / "cancelled_invoices.csv",
    }
    clean_df.to_csv(paths["cleaned_transactions"], index=False)
    returns_df.to_csv(paths["returns_transactions"], index=False)
    cancelled_df.to_csv(paths["cancelled_invoices"], index=False)
    return paths


def export_dataframe_to_csv(df: pd.DataFrame) -> bytes:
    """Encode a DataFrame as UTF-8 (BOM) CSV bytes for download buttons."""
    if df is None:
        return b""
    return df.to_csv(index=False).encode("utf-8-sig")


def persist_uploaded_file(file_bytes: bytes, filename: str, raw_dir: Union[str, Path]) -> Path:
    """Save an uploaded file into ``data/raw`` with a safe, timestamped name.

    This gives every run a reproducible input artefact while never overwriting
    a previously uploaded file with the same name.
    """
    if not file_bytes:
        raise DatasetValidationError("Cannot save an empty upload.")

    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(filename).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem).strip("._") or "dataset"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = target_dir / f"{stem}_{timestamp}{suffix}"

    destination.write_bytes(file_bytes)
    return destination


# ===========================================================================
# Analysis (formerly src/analysis.py)
# ===========================================================================
GUEST_ID = "GUEST"


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def filter_transactions(
    df: pd.DataFrame,
    start_date: date | pd.Timestamp | str | None = None,
    end_date: date | pd.Timestamp | str | None = None,
    countries: list[str] | None = None,
    products: list[str] | None = None,
    search_text: str | None = None,
) -> pd.DataFrame:
    """Apply interactive date, country, product and free-text filters safely."""
    if df is None:
        return pd.DataFrame()
    if df.empty:
        return df.copy()

    out = df.copy()
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
    out = out[out["InvoiceDate"].notna()].copy()

    if start_date is not None:
        start_ts = pd.Timestamp(start_date).normalize()
        out = out[out["InvoiceDate"].dt.normalize() >= start_ts]

    if end_date is not None:
        end_ts = pd.Timestamp(end_date).normalize()
        out = out[out["InvoiceDate"].dt.normalize() <= end_ts]

    if countries:
        valid_countries = [c for c in countries if c and c != "All"]
        if valid_countries:
            out = out[out["Country"].isin(valid_countries)]

    if products:
        valid_products = [p for p in products if p and p != "All"]
        if valid_products:
            out = out[out["Description"].isin(valid_products)]

    if search_text and search_text.strip():
        needle = search_text.strip().lower()
        mask = (
            out["Description"].astype(str).str.lower().str.contains(needle, na=False, regex=False)
            | out["StockCode"].astype(str).str.lower().str.contains(needle, na=False, regex=False)
            | out["InvoiceNo"].astype(str).str.lower().str.contains(needle, na=False, regex=False)
        )
        out = out[mask]

    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------
def _returned_value(returns_df: pd.DataFrame | None) -> float:
    if returns_df is None or returns_df.empty or "LineTotal" not in returns_df.columns:
        return 0.0
    negative = pd.to_numeric(returns_df["LineTotal"], errors="coerce").fillna(0.0)
    return round(float(negative[negative < 0].abs().sum()), 2)


def compute_kpis(
    clean_df: pd.DataFrame,
    returns_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Calculate core sales, order, customer and net-revenue KPIs."""
    returned_val = _returned_value(returns_df)

    if clean_df is None or clean_df.empty:
        return {
            "gross_revenue": 0.0,
            "returned_value": returned_val,
            "net_revenue": round(-returned_val, 2),
            "total_orders": 0,
            "total_units": 0,
            "unique_customers": 0,
            "avg_order_value": 0.0,
            "avg_item_price": 0.0,
            "return_rate_pct": 0.0,
        }

    gross_revenue = float(clean_df["LineTotal"].sum())
    total_orders = int(clean_df["InvoiceNo"].nunique())
    total_units = int(round(float(clean_df["Quantity"].sum())))
    identified_mask = clean_df["CustomerID"].notna() & (
        clean_df["CustomerID"].astype(str) != GUEST_ID
    )
    unique_customers = int(clean_df.loc[identified_mask, "CustomerID"].nunique())
    aov = gross_revenue / total_orders if total_orders > 0 else 0.0
    avg_price = float(clean_df["UnitPrice"].mean()) if len(clean_df) > 0 else 0.0
    return_rate = (returned_val / gross_revenue * 100.0) if gross_revenue > 0 else 0.0

    return {
        "gross_revenue": round(gross_revenue, 2),
        "returned_value": returned_val,
        "net_revenue": round(gross_revenue - returned_val, 2),
        "total_orders": total_orders,
        "total_units": total_units,
        "unique_customers": unique_customers,
        "avg_order_value": round(aov, 2),
        "avg_item_price": round(avg_price, 2),
        "return_rate_pct": round(return_rate, 2),
    }


# ---------------------------------------------------------------------------
# Trends
# ---------------------------------------------------------------------------
def get_sales_trends(clean_df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Compute sales trends for daily (``D``), monthly (``M``), quarterly (``Q``)
    or yearly (``Y``) buckets, including period-over-period growth (%)."""
    cols = ["Period", "Revenue", "Orders", "Units", "AOV", "GrowthPct"]
    if clean_df is None or clean_df.empty:
        return pd.DataFrame(columns=cols)

    df = clean_df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df[df["InvoiceDate"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    freq = (freq or "M").upper()

    if freq == "D":
        working = df.assign(_period=df["InvoiceDate"].dt.floor("D"))
        grouped = (
            working.groupby("_period", as_index=False)
            .agg(
                Revenue=("LineTotal", "sum"),
                Orders=("InvoiceNo", "nunique"),
                Units=("Quantity", "sum"),
            )
            .sort_values("_period")
            .reset_index(drop=True)
        )
        grouped["Period"] = grouped["_period"].dt.strftime("%Y-%m-%d")
    else:
        if freq == "Q":
            working = df.assign(_period=df["InvoiceDate"].dt.to_period("Q"))
        elif freq == "Y":
            working = df.assign(_period=df["InvoiceDate"].dt.year)
        else:  # monthly
            working = df.assign(_period=df["InvoiceDate"].dt.to_period("M"))

        grouped = (
            working.groupby("_period", as_index=False)
            .agg(
                Revenue=("LineTotal", "sum"),
                Orders=("InvoiceNo", "nunique"),
                Units=("Quantity", "sum"),
            )
            .sort_values("_period")
            .reset_index(drop=True)
        )
        grouped["Period"] = grouped["_period"].astype(str)

    grouped["Revenue"] = grouped["Revenue"].round(2)
    grouped["Units"] = grouped["Units"].round(0).astype(int)
    grouped["AOV"] = np.where(
        grouped["Orders"] > 0,
        (grouped["Revenue"] / grouped["Orders"]).round(2),
        0.0,
    )
    grouped["GrowthPct"] = (grouped["Revenue"].pct_change() * 100.0).round(2)
    return grouped[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------
def get_product_analysis(clean_df: pd.DataFrame, top_n: int = 10) -> dict[str, pd.DataFrame]:
    """Top products by units and revenue, bottom performers, and revenue share."""
    base_cols = [
        "StockCode",
        "Description",
        "Revenue",
        "UnitsSold",
        "Orders",
        "AvgUnitPrice",
        "RevenueSharePct",
        "CumulativeSharePct",
    ]
    if clean_df is None or clean_df.empty:
        empty = pd.DataFrame(columns=base_cols)
        return {
            "top_by_quantity": empty.copy(),
            "top_by_revenue": empty.copy(),
            "bottom_by_revenue": empty.copy(),
            "all_products": empty.copy(),
        }

    top_n = max(1, int(top_n))
    total_rev = float(clean_df["LineTotal"].sum())

    prod = clean_df.groupby(["StockCode", "Description"], as_index=False).agg(
        Revenue=("LineTotal", "sum"),
        UnitsSold=("Quantity", "sum"),
        Orders=("InvoiceNo", "nunique"),
        AvgUnitPrice=("UnitPrice", "mean"),
    )
    prod = prod.sort_values(["Revenue", "UnitsSold"], ascending=[False, False]).reset_index(drop=True)
    prod["Revenue"] = prod["Revenue"].round(2)
    prod["UnitsSold"] = prod["UnitsSold"].round(0).astype(int)
    prod["AvgUnitPrice"] = prod["AvgUnitPrice"].round(2)
    prod["RevenueSharePct"] = (
        (prod["Revenue"] / total_rev * 100.0).round(2) if total_rev > 0 else 0.0
    )
    prod["CumulativeSharePct"] = prod["RevenueSharePct"].cumsum().clip(upper=100.0).round(2)

    return {
        "top_by_quantity": prod.sort_values(
            ["UnitsSold", "Revenue"], ascending=[False, False]
        ).head(top_n)[base_cols].reset_index(drop=True),
        "top_by_revenue": prod.head(top_n)[base_cols].reset_index(drop=True),
        "bottom_by_revenue": prod.sort_values(
            ["Revenue", "UnitsSold"], ascending=[True, True]
        ).head(top_n)[base_cols].reset_index(drop=True),
        "all_products": prod[base_cols],
    }


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------
def get_customer_analysis(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Repeat vs. one-time customers, top spenders and purchase frequency."""
    empty_top = pd.DataFrame(
        columns=["CustomerID", "Country", "TotalSpend", "Orders", "Units", "AvgOrderValue"]
    )
    empty_freq = pd.DataFrame(columns=["OrderCount", "Customers", "Revenue"])
    empty_repeat = pd.DataFrame(
        columns=["CustomerType", "Customers", "CustomerPct", "Revenue", "RevenuePct"]
    )

    empty_result: dict[str, Any] = {
        "top_customers": empty_top,
        "repeat_summary": empty_repeat,
        "frequency_dist": empty_freq,
        "repeat_customers_count": 0,
        "one_time_customers_count": 0,
    }

    if clean_df is None or clean_df.empty:
        return empty_result

    identified = clean_df[
        clean_df["CustomerID"].notna() & (clean_df["CustomerID"].astype(str) != GUEST_ID)
    ].copy()
    if identified.empty:
        return empty_result

    country_map = (
        identified.groupby(["CustomerID", "Country"], as_index=False)["LineTotal"]
        .sum()
        .sort_values("LineTotal", ascending=False)
        .drop_duplicates("CustomerID")
        .set_index("CustomerID")["Country"]
    )

    cust = identified.groupby("CustomerID", as_index=False).agg(
        TotalSpend=("LineTotal", "sum"),
        Orders=("InvoiceNo", "nunique"),
        Units=("Quantity", "sum"),
    )
    cust["Country"] = cust["CustomerID"].map(country_map).fillna("Unspecified")
    cust["AvgOrderValue"] = np.where(
        cust["Orders"] > 0, (cust["TotalSpend"] / cust["Orders"]).round(2), 0.0
    )
    cust["TotalSpend"] = cust["TotalSpend"].round(2)
    cust["Units"] = cust["Units"].round(0).astype(int)

    top_customers = (
        cust.sort_values("TotalSpend", ascending=False)
        .head(15)[["CustomerID", "Country", "TotalSpend", "Orders", "Units", "AvgOrderValue"]]
        .reset_index(drop=True)
    )

    cust["CustomerType"] = np.where(cust["Orders"] > 1, "Repeat Customer", "One-Time Customer")
    total_cust = len(cust)
    total_cust_rev = float(cust["TotalSpend"].sum())

    repeat_summary = cust.groupby("CustomerType", as_index=False).agg(
        Customers=("CustomerID", "nunique"),
        Revenue=("TotalSpend", "sum"),
    )
    repeat_summary["CustomerPct"] = (
        (repeat_summary["Customers"] / total_cust * 100.0).round(2) if total_cust > 0 else 0.0
    )
    repeat_summary["RevenuePct"] = (
        (repeat_summary["Revenue"] / total_cust_rev * 100.0).round(2) if total_cust_rev > 0 else 0.0
    )
    repeat_summary["Revenue"] = repeat_summary["Revenue"].round(2)
    repeat_summary = repeat_summary.sort_values("Revenue", ascending=False).reset_index(drop=True)

    freq_dist = (
        cust.groupby("Orders", as_index=False)
        .agg(Customers=("CustomerID", "nunique"), Revenue=("TotalSpend", "sum"))
        .rename(columns={"Orders": "OrderCount"})
        .sort_values("OrderCount")
        .reset_index(drop=True)
    )
    freq_dist["Revenue"] = freq_dist["Revenue"].round(2)

    return {
        "top_customers": top_customers,
        "repeat_summary": repeat_summary,
        "frequency_dist": freq_dist,
        "repeat_customers_count": int((cust["Orders"] > 1).sum()),
        "one_time_customers_count": int((cust["Orders"] == 1).sum()),
    }


# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------
def get_geographical_analysis(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Country-wise revenue, orders, units, unique customers, AOV and share %."""
    cols = ["Country", "Revenue", "RevenueSharePct", "Orders", "Units", "UniqueCustomers", "AOV"]
    if clean_df is None or clean_df.empty:
        return pd.DataFrame(columns=cols)

    total_rev = float(clean_df["LineTotal"].sum())
    df = clean_df.copy()
    df["_id_cust"] = np.where(
        df["CustomerID"].notna() & (df["CustomerID"].astype(str) != GUEST_ID),
        df["CustomerID"].astype(str),
        np.nan,
    )

    geo = df.groupby("Country", as_index=False).agg(
        Revenue=("LineTotal", "sum"),
        Orders=("InvoiceNo", "nunique"),
        Units=("Quantity", "sum"),
        UniqueCustomers=("_id_cust", "nunique"),
    )
    geo = geo.sort_values("Revenue", ascending=False).reset_index(drop=True)
    geo["Revenue"] = geo["Revenue"].round(2)
    geo["Units"] = geo["Units"].round(0).astype(int)
    geo["RevenueSharePct"] = (
        (geo["Revenue"] / total_rev * 100.0).round(2) if total_rev > 0 else 0.0
    )
    geo["AOV"] = np.where(geo["Orders"] > 0, (geo["Revenue"] / geo["Orders"]).round(2), 0.0)
    return geo[cols]


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------
def get_returns_analysis(
    returns_df: pd.DataFrame,
    cancelled_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Analyse return frequency, cancellations, returned value and top items.

    When ``cancelled_df`` is supplied it is intersected with the invoices that
    survive the dashboard filters, so the cancellation metrics always match the
    visible date/country/product selection.
    """
    empty_products = pd.DataFrame(
        columns=["StockCode", "Description", "ReturnItems", "ReturnedValue"]
    )
    empty_monthly = pd.DataFrame(columns=["YearMonth", "ReturnItems", "ReturnedValue"])
    empty_result: dict[str, Any] = {
        "total_return_rows": 0,
        "distinct_return_invoices": 0,
        "cancelled_invoice_rows": 0,
        "distinct_cancelled_invoices": 0,
        "total_returned_value": 0.0,
        "top_returned_products": empty_products,
        "monthly_returns": empty_monthly,
    }

    if returns_df is None or returns_df.empty:
        return empty_result

    rdf = returns_df.copy()
    rdf["InvoiceDate"] = pd.to_datetime(rdf["InvoiceDate"], errors="coerce")
    rdf["ReturnAmount"] = np.where(
        pd.to_numeric(rdf["LineTotal"], errors="coerce").fillna(0.0) < 0,
        pd.to_numeric(rdf["LineTotal"], errors="coerce").fillna(0.0).abs(),
        0.0,
    )

    if "is_cancelled_invoice" in rdf.columns:
        is_cancel = rdf["is_cancelled_invoice"].fillna(False).astype(bool)
    else:
        is_cancel = rdf["InvoiceNo"].astype(str).str.upper().str.startswith("C")

    if cancelled_df is None or cancelled_df.empty:
        cdf = rdf[is_cancel].copy()
    else:
        allowed_invoices = set(rdf.loc[is_cancel, "InvoiceNo"].astype(str))
        filtered_cancelled = cancelled_df[
            cancelled_df["InvoiceNo"].astype(str).isin(allowed_invoices)
        ]
        cdf = filtered_cancelled if not filtered_cancelled.empty else rdf[is_cancel].copy()

    positive_returns = rdf[rdf["ReturnAmount"] > 0]
    if positive_returns.empty:
        top_prod = empty_products.copy()
    else:
        top_prod = (
            positive_returns.groupby(["StockCode", "Description"], as_index=False)
            .agg(
                ReturnItems=("InvoiceNo", "count"),
                ReturnedValue=("ReturnAmount", "sum"),
            )
            .sort_values("ReturnedValue", ascending=False)
            .head(10)
            .reset_index(drop=True)
        )
        top_prod["ReturnedValue"] = top_prod["ReturnedValue"].round(2)

    valid_dates = rdf[rdf["InvoiceDate"].notna()].copy()
    if valid_dates.empty:
        monthly = empty_monthly
    else:
        valid_dates["YearMonth"] = valid_dates["InvoiceDate"].dt.to_period("M").astype(str)
        monthly = (
            valid_dates.groupby("YearMonth", as_index=False)
            .agg(
                ReturnItems=("InvoiceNo", "count"),
                ReturnedValue=("ReturnAmount", "sum"),
            )
            .sort_values("YearMonth")
            .reset_index(drop=True)
        )
        monthly["ReturnedValue"] = monthly["ReturnedValue"].round(2)

    return {
        "total_return_rows": int(len(rdf)),
        "distinct_return_invoices": int(rdf["InvoiceNo"].nunique()),
        "cancelled_invoice_rows": int(len(cdf)),
        "distinct_cancelled_invoices": int(cdf["InvoiceNo"].nunique()) if not cdf.empty else 0,
        "total_returned_value": round(float(rdf["ReturnAmount"].sum()), 2),
        "top_returned_products": top_prod,
        "monthly_returns": monthly,
    }


# ---------------------------------------------------------------------------
# Insights
# ---------------------------------------------------------------------------
def generate_business_insights(
    clean_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    rfm_df: pd.DataFrame | None = None,
) -> dict[str, list[str]]:
    """Generate factual, data-backed findings and actionable recommendations."""
    insights: dict[str, list[str]] = {
        "key_findings": [],
        "growth_opportunities": [],
        "retention_and_product_actions": [],
    }

    if clean_df is None or clean_df.empty:
        insights["key_findings"].append("No completed transactions available in the current selection.")
        return insights

    kpis = compute_kpis(clean_df, returns_df)
    prod_data = get_product_analysis(clean_df, top_n=5)
    geo_data = get_geographical_analysis(clean_df)
    cust_data = get_customer_analysis(clean_df)

    insights["key_findings"].append(
        f"Gross revenue stands at {kpis['gross_revenue']:,.2f} across {kpis['total_orders']:,} completed "
        f"orders and {kpis['total_units']:,} units sold (AOV: {kpis['avg_order_value']:,.2f}); after "
        f"{kpis['returned_value']:,.2f} in return/cancellation deductions, net revenue is "
        f"{kpis['net_revenue']:,.2f}."
    )

    if not prod_data["top_by_revenue"].empty:
        top_p = prod_data["top_by_revenue"].iloc[0]
        top_5_share = float(prod_data["top_by_revenue"]["RevenueSharePct"].sum())
        insights["key_findings"].append(
            f"Top revenue item is '{top_p['Description']}' ({top_p['Revenue']:,.2f}, "
            f"{top_p['RevenueSharePct']}% share), while the top 5 items account for {top_5_share:.2f}% of revenue."
        )

    if not geo_data.empty:
        top_c = geo_data.iloc[0]
        insights["key_findings"].append(
            f"Primary market is {top_c['Country']} with {top_c['Revenue']:,.2f} "
            f"({top_c['RevenueSharePct']}% of revenue) across {int(top_c['Orders']):,} orders."
        )

    if not cust_data["repeat_summary"].empty:
        rep_row = cust_data["repeat_summary"][
            cust_data["repeat_summary"]["CustomerType"] == "Repeat Customer"
        ]
        if not rep_row.empty:
            insights["key_findings"].append(
                f"Repeat customers ({cust_data['repeat_customers_count']:,}) generate "
                f"{float(rep_row.iloc[0]['RevenuePct']):.2f}% of identified customer revenue compared to "
                f"{cust_data['one_time_customers_count']:,} one-time buyers."
            )

    if len(geo_data) > 1:
        non_primary = geo_data.iloc[1:4]
        names = ", ".join(
            f"{row['Country']} ({row['RevenueSharePct']}%)" for _, row in non_primary.iterrows()
        )
        insights["growth_opportunities"].append(
            f"Expand regional merchandising and shipping incentives in secondary markets such as {names}."
        )

    if cust_data["one_time_customers_count"] > 0:
        insights["growth_opportunities"].append(
            f"Convert a fraction of the {cust_data['one_time_customers_count']:,} one-time buyers into "
            "repeat customers via post-purchase follow-ups and replenishment nudges."
        )

    monthly = get_sales_trends(clean_df, freq="M")
    if len(monthly) >= 2:
        best_month = monthly.loc[monthly["Revenue"].idxmax()]
        insights["growth_opportunities"].append(
            f"Peak sales month was {best_month['Period']} ({best_month['Revenue']:,.2f}); align stock "
            "levels and promotional calendars ahead of peak demand windows."
        )

    if not prod_data["bottom_by_revenue"].empty:
        low_p = prod_data["bottom_by_revenue"].iloc[0]
        insights["retention_and_product_actions"].append(
            f"Review low-performing items starting with '{low_p['Description']}' "
            f"({low_p['Revenue']:,.2f} revenue) to decide between bundling, price testing, or catalog pruning."
        )

    if rfm_df is not None and not rfm_df.empty and "Segment" in rfm_df.columns:
        at_risk = int((rfm_df["Segment"] == "At-Risk Customers").sum())
        champions = int((rfm_df["Segment"] == "Champions").sum())
        insights["retention_and_product_actions"].append(
            f"Prioritise retention outreach for {at_risk:,} At-Risk customers while protecting loyalty "
            f"among {champions:,} Champions."
        )

    return insights


# ===========================================================================
# Customer segmentation (formerly src/customer_segmentation.py)
# ===========================================================================
SEGMENT_ORDER: list[str] = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "New Customers",
    "At-Risk Customers",
    "Hibernating Customers",
]

SEGMENT_COLORS: dict[str, str] = {
    "Champions": "#16a34a",
    "Loyal Customers": "#2563eb",
    "Potential Loyalists": "#0891b2",
    "New Customers": "#7c3aed",
    "At-Risk Customers": "#d97706",
    "Hibernating Customers": "#dc2626",
}

SEGMENT_RECOMMENDATIONS: dict[str, str] = {
    "Champions": (
        "Reward with early access to new collections, loyalty perks, and referral incentives; "
        "avoid over-discounting high-margin repeat buyers."
    ),
    "Loyal Customers": (
        "Maintain steady engagement via personalised product bundles and cross-sell recommendations "
        "based on past order history."
    ),
    "Potential Loyalists": (
        "Encourage second and third purchases through targeted post-purchase offers, free-shipping "
        "thresholds, and tailored reminders."
    ),
    "New Customers": (
        "Deliver a strong onboarding experience, highlight best-selling staples, and offer a timely "
        "second-order incentive within 30 days."
    ),
    "At-Risk Customers": (
        "Run win-back campaigns with relevant product reminders or time-bound offers before they lapse "
        "permanently."
    ),
    "Hibernating Customers": (
        "Keep reactivation costs low with occasional high-relevance updates or clearance/seasonal "
        "highlights rather than heavy ad spend."
    ),
}

RFM_COLUMNS: list[str] = [
    "CustomerID",
    "Country",
    "LastPurchaseDate",
    "Recency",
    "Frequency",
    "Monetary",
    "AvgOrderValue",
]


def _score_series_1_to_5(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Assign integer scores from 1 to 5 safely across small/skewed samples.

    ``ascending=True`` gives higher values higher scores. ``ascending=False``
    is used for Recency, where *fewer days* is better.
    """
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    n = len(s)
    if n == 0:
        return pd.Series([], index=series.index, dtype=int)
    if n == 1 or s.nunique() == 1:
        return pd.Series([3] * n, index=series.index, dtype=int)

    # Breaking ties with method="first" avoids duplicate qcut bin edges.
    ranks = s.rank(method="first", ascending=ascending)
    bins = min(5, n)
    try:
        scored = pd.qcut(ranks, q=bins, labels=list(range(1, bins + 1)))
        result = scored.astype(int)
    except ValueError:
        span = max(float(ranks.max() - ranks.min()), 1e-9)
        scaled = ((ranks - ranks.min()) / span) * 4 + 1
        result = scaled.round().clip(1, 5).astype(int)

    # Rescale 1..bins to the full 1..5 ladder when the sample is tiny.
    if bins < 5:
        mapped = ((result - 1) / max(bins - 1, 1)) * 4 + 1
        result = mapped.round().clip(1, 5).astype(int)

    return result


def _map_segment(r_score: int, f_score: int, m_score: int) -> str:
    """Transparent rule-based mapping from R, F, M scores (1-5) to segments."""
    fm_avg = (f_score + m_score) / 2.0
    if r_score >= 4 and f_score >= 4 and m_score >= 4:
        return "Champions"
    if r_score >= 3 and f_score >= 3:
        return "Loyal Customers"
    if r_score >= 4 and f_score <= 1:
        return "New Customers"
    if (r_score >= 4 and f_score == 2) or (r_score == 3 and f_score <= 2):
        return "Potential Loyalists"
    if r_score <= 2 and fm_avg >= 2.5:
        return "At-Risk Customers"
    return "Hibernating Customers"


def compute_rfm(
    clean_df: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Calculate Recency, Frequency and Monetary metrics per identified customer.

    Anonymous ``GUEST`` rows are excluded from individual profiles. ``Recency``
    is measured in days from the last transaction in the dataset (plus one day),
    or from an explicitly supplied ``reference_date``.
    """
    if clean_df is None or clean_df.empty:
        return pd.DataFrame(columns=RFM_COLUMNS)

    identified = clean_df[
        clean_df["CustomerID"].notna()
        & (clean_df["CustomerID"].astype(str).str.strip() != "")
        & (clean_df["CustomerID"].astype(str) != "GUEST")
    ].copy()
    if identified.empty:
        return pd.DataFrame(columns=RFM_COLUMNS)

    identified["InvoiceDate"] = pd.to_datetime(identified["InvoiceDate"], errors="coerce")
    identified = identified[identified["InvoiceDate"].notna()].copy()
    if identified.empty:
        return pd.DataFrame(columns=RFM_COLUMNS)

    if reference_date is None:
        # DateOffset avoids NumPy's deprecated "generic" timedelta unit.
        ref_dt = identified["InvoiceDate"].max() + pd.DateOffset(days=1)
    else:
        ref_dt = pd.Timestamp(reference_date)

    # Primary country per customer = country with the highest spend.
    country_lookup = (
        identified.groupby(["CustomerID", "Country"], as_index=False)["LineTotal"]
        .sum()
        .sort_values("LineTotal", ascending=False)
        .drop_duplicates("CustomerID")
        .set_index("CustomerID")["Country"]
    )

    grouped = identified.groupby("CustomerID", as_index=False).agg(
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("LineTotal", "sum"),
    )

    grouped["Recency"] = (
        (ref_dt - grouped["LastPurchaseDate"]).dt.days.clip(lower=0).astype(int)
    )
    grouped["Frequency"] = grouped["Frequency"].astype(int)
    grouped["Monetary"] = grouped["Monetary"].round(2)
    grouped["AvgOrderValue"] = np.where(
        grouped["Frequency"] > 0,
        (grouped["Monetary"] / grouped["Frequency"]).round(2),
        0.0,
    )
    grouped["Country"] = grouped["CustomerID"].map(country_lookup).fillna("Unspecified")

    return grouped[RFM_COLUMNS].sort_values("Monetary", ascending=False).reset_index(drop=True)


def score_and_segment_rfm(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Score R, F, M on a 1-5 scale and assign each customer to a segment."""
    if rfm_df is None or rfm_df.empty:
        return pd.DataFrame(columns=[*RFM_COLUMNS, "R_Score", "F_Score", "M_Score", "RFM_Score", "Segment"])

    df = rfm_df.copy()
    df["R_Score"] = _score_series_1_to_5(df["Recency"], ascending=False)
    df["F_Score"] = _score_series_1_to_5(df["Frequency"], ascending=True)
    df["M_Score"] = _score_series_1_to_5(df["Monetary"], ascending=True)

    df["RFM_Score"] = (
        df["R_Score"].astype(str) + df["F_Score"].astype(str) + df["M_Score"].astype(str)
    )
    df["Segment"] = [
        _map_segment(int(r), int(f), int(m))
        for r, f, m in zip(df["R_Score"], df["F_Score"], df["M_Score"])
    ]
    return df


def get_segment_summary(segmented_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customers, share %, revenue and averages per segment."""
    cols = [
        "Segment",
        "Customers",
        "CustomerSharePct",
        "TotalRevenue",
        "RevenueSharePct",
        "AvgRecencyDays",
        "AvgFrequency",
        "RecommendedAction",
    ]
    if segmented_df is None or segmented_df.empty:
        return pd.DataFrame(columns=cols)

    total_customers = len(segmented_df)
    total_revenue = float(segmented_df["Monetary"].sum())

    summary = segmented_df.groupby("Segment", as_index=False).agg(
        Customers=("CustomerID", "nunique"),
        TotalRevenue=("Monetary", "sum"),
        AvgRecencyDays=("Recency", "mean"),
        AvgFrequency=("Frequency", "mean"),
    )
    summary["CustomerSharePct"] = (
        (summary["Customers"] / total_customers * 100.0).round(2) if total_customers > 0 else 0.0
    )
    summary["RevenueSharePct"] = (
        (summary["TotalRevenue"] / total_revenue * 100.0).round(2) if total_revenue > 0 else 0.0
    )
    summary["TotalRevenue"] = summary["TotalRevenue"].round(2)
    summary["AvgRecencyDays"] = summary["AvgRecencyDays"].round(1)
    summary["AvgFrequency"] = summary["AvgFrequency"].round(2)
    summary["RecommendedAction"] = summary["Segment"].map(SEGMENT_RECOMMENDATIONS).fillna("")

    order_map = {name: index for index, name in enumerate(SEGMENT_ORDER)}
    summary["_order"] = summary["Segment"].map(order_map).fillna(len(SEGMENT_ORDER))
    summary = (
        summary.sort_values(["_order", "TotalRevenue"], ascending=[True, False])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    return summary[cols]


def get_segment_recommendations() -> dict[str, str]:
    """Return business action recommendations keyed by RFM segment."""
    return dict(SEGMENT_RECOMMENDATIONS)


# ===========================================================================
# Database (formerly src/database.py)
# ===========================================================================
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    InvoiceNo TEXT NOT NULL,
    StockCode TEXT NOT NULL,
    Description TEXT NOT NULL,
    Quantity REAL NOT NULL,
    InvoiceDate TEXT NOT NULL,
    UnitPrice REAL NOT NULL,
    CustomerID TEXT NOT NULL,
    has_customer_id INTEGER NOT NULL DEFAULT 1,
    Country TEXT NOT NULL,
    LineTotal REAL NOT NULL,
    YearMonth TEXT NOT NULL,
    Year INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tx_invoice ON transactions(InvoiceNo);
CREATE INDEX IF NOT EXISTS idx_tx_customer ON transactions(CustomerID);
CREATE INDEX IF NOT EXISTS idx_tx_country ON transactions(Country);
CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(InvoiceDate);
CREATE INDEX IF NOT EXISTS idx_tx_stock ON transactions(StockCode);

CREATE TABLE IF NOT EXISTS returns_cancellations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    InvoiceNo TEXT NOT NULL,
    StockCode TEXT NOT NULL,
    Description TEXT NOT NULL,
    Quantity REAL NOT NULL,
    InvoiceDate TEXT NOT NULL,
    UnitPrice REAL NOT NULL,
    CustomerID TEXT NOT NULL,
    Country TEXT NOT NULL,
    LineTotal REAL NOT NULL,
    ReturnAmount REAL NOT NULL,
    is_cancelled_invoice INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_ret_invoice ON returns_cancellations(InvoiceNo);
CREATE INDEX IF NOT EXISTS idx_ret_country ON returns_cancellations(Country);

CREATE TABLE IF NOT EXISTS rfm_segments (
    CustomerID TEXT PRIMARY KEY,
    Recency INTEGER NOT NULL,
    Frequency INTEGER NOT NULL,
    Monetary REAL NOT NULL,
    R_Score INTEGER NOT NULL,
    F_Score INTEGER NOT NULL,
    M_Score INTEGER NOT NULL,
    RFM_Score TEXT NOT NULL,
    Segment TEXT NOT NULL
);
"""

TX_INSERT_SQL = """
INSERT INTO transactions (
    InvoiceNo, StockCode, Description, Quantity, InvoiceDate,
    UnitPrice, CustomerID, has_customer_id, Country, LineTotal,
    YearMonth, Year
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

RET_INSERT_SQL = """
INSERT INTO returns_cancellations (
    InvoiceNo, StockCode, Description, Quantity, InvoiceDate,
    UnitPrice, CustomerID, Country, LineTotal, ReturnAmount,
    is_cancelled_invoice
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

RFM_INSERT_SQL = """
INSERT INTO rfm_segments (
    CustomerID, Recency, Frequency, Monetary,
    R_Score, F_Score, M_Score, RFM_Score, Segment
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


# ---------------------------------------------------------------------------
# Connection / schema
# ---------------------------------------------------------------------------
def init_database(db_path: Union[str, Path]) -> sqlite3.Connection:
    """Create the SQLite file, parent directories, and tables if needed."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def database_exists(db_path: Union[str, Path]) -> bool:
    return Path(db_path).is_file()


def get_table_counts(db_path: Union[str, Path]) -> dict[str, int]:
    """Row counts for each table (used by the dashboard status panel)."""
    if not database_exists(db_path):
        return {"transactions": 0, "returns_cancellations": 0, "rfm_segments": 0}
    conn = init_database(db_path)
    try:
        counts: dict[str, int] = {}
        for table in ("transactions", "returns_cancellations", "rfm_segments"):
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return counts
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _as_bool_int(value: Any, default: bool = False) -> int:
    """Convert a possibly-NaN pandas value to 0/1 without `bool(nan) is True`."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NaT:
        return 1 if default else 0
    try:
        if pd.isna(value):
            return 1 if default else 0
    except (TypeError, ValueError):
        pass
    return 1 if bool(value) else 0


def _timestamp(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value)


def _transaction_rows(df: pd.DataFrame) -> Iterator[tuple[Any, ...]]:
    for row in df.itertuples(index=False):
        ts = _timestamp(row.InvoiceDate)
        year_month = getattr(row, "YearMonth", None)
        if year_month is None or (isinstance(year_month, float) and pd.isna(year_month)):
            year_month = ts.strftime("%Y-%m")
        year = getattr(row, "Year", None)
        if year is None or (isinstance(year, float) and pd.isna(year)):
            year = ts.year
        yield (
            str(row.InvoiceNo),
            str(row.StockCode),
            str(row.Description),
            float(row.Quantity),
            ts.isoformat(),
            float(row.UnitPrice),
            str(row.CustomerID),
            _as_bool_int(getattr(row, "has_customer_id", True), default=True),
            str(row.Country),
            float(row.LineTotal),
            str(year_month),
            int(year),
        )


def _return_rows(df: pd.DataFrame) -> Iterator[tuple[Any, ...]]:
    for row in df.itertuples(index=False):
        line_total = float(row.LineTotal)
        return_amount = getattr(row, "ReturnAmount", None)
        if return_amount is None or (isinstance(return_amount, float) and pd.isna(return_amount)):
            return_amount = abs(line_total) if line_total < 0 else 0.0
        cancelled = getattr(row, "is_cancelled_invoice", None)
        if cancelled is None:
            cancelled = str(row.InvoiceNo).upper().startswith("C")
        yield (
            str(row.InvoiceNo),
            str(row.StockCode),
            str(row.Description),
            float(row.Quantity),
            _timestamp(row.InvoiceDate).isoformat(),
            float(row.UnitPrice),
            str(row.CustomerID),
            str(row.Country),
            line_total,
            float(return_amount),
            _as_bool_int(cancelled),
        )


def _rfm_rows(df: pd.DataFrame) -> Iterator[tuple[Any, ...]]:
    for row in df.itertuples(index=False):
        yield (
            str(row.CustomerID),
            int(row.Recency),
            int(row.Frequency),
            float(row.Monetary),
            int(row.R_Score),
            int(row.F_Score),
            int(row.M_Score),
            str(row.RFM_Score),
            str(row.Segment),
        )


def _insert_in_batches(
    conn: sqlite3.Connection,
    sql: str,
    rows: Iterable[tuple[Any, ...]],
    batch_size: int = 5_000,
) -> int:
    """Insert rows in batches; returns the number of rows written."""
    written = 0
    batch: list[tuple[Any, ...]] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= batch_size:
            conn.executemany(sql, batch)
            written += len(batch)
            batch.clear()
    if batch:
        conn.executemany(sql, batch)
        written += len(batch)
    return written


def load_data_to_db(
    db_path: Union[str, Path],
    clean_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    rfm_df: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Replace table contents with the supplied DataFrames.

    Tables are cleared and repopulated inside a single transaction, so a failed
    load never leaves a half-written database behind.
    """
    conn = init_database(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM transactions")
            conn.execute("DELETE FROM returns_cancellations")
            conn.execute("DELETE FROM rfm_segments")

            tx_count = 0
            if clean_df is not None and not clean_df.empty:
                tx_count = _insert_in_batches(conn, TX_INSERT_SQL, _transaction_rows(clean_df))

            ret_count = 0
            if returns_df is not None and not returns_df.empty:
                ret_count = _insert_in_batches(conn, RET_INSERT_SQL, _return_rows(returns_df))

            rfm_count = 0
            if rfm_df is not None and not rfm_df.empty:
                rfm_count = _insert_in_batches(conn, RFM_INSERT_SQL, _rfm_rows(rfm_df))

        # SQLite keeps freed pages after DELETE, so switching from a large
        # dataset to a small one would leave a bloated file. Reclaim space only
        # when the freelist is significant (VACUUM cannot run in a transaction).
        try:
            freelist = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
            if freelist > 2_000:
                conn.execute("VACUUM")
        except sqlite3.DatabaseError:
            pass

        return {
            "transactions_loaded": tx_count,
            "returns_loaded": ret_count,
            "rfm_loaded": rfm_count,
        }
    finally:
        conn.close()


def run_query(
    db_path: Union[str, Path],
    sql: str,
    params: Union[tuple[Any, ...], list[Any], None] = (),
) -> pd.DataFrame:
    """Execute a parameterised SQL query and return results as a DataFrame."""
    conn = init_database(db_path)
    try:
        return pd.read_sql_query(sql, conn, params=list(params or []))
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------
def _build_tx_filter(
    start_date: str | None = None,
    end_date: str | None = None,
    country: str | None = None,
    product: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = ["1=1"]
    params: list[Any] = []
    if start_date:
        clauses.append("date(InvoiceDate) >= date(?)")
        params.append(start_date)
    if end_date:
        clauses.append("date(InvoiceDate) <= date(?)")
        params.append(end_date)
    if country and country != "All":
        clauses.append("Country = ?")
        params.append(country)
    if product and product != "All":
        clauses.append("Description = ?")
        params.append(product)
    return " AND ".join(clauses), params


# ---------------------------------------------------------------------------
# The ten analytical queries
# ---------------------------------------------------------------------------
def q01_total_revenue(
    db_path: Union[str, Path],
    start_date: str | None = None,
    end_date: str | None = None,
    country: str | None = None,
) -> pd.DataFrame:
    """1. Total revenue, completed orders, units sold and unique customers."""
    where_sql, params = _build_tx_filter(start_date=start_date, end_date=end_date, country=country)
    sql = f"""
    SELECT
        ROUND(COALESCE(SUM(LineTotal), 0), 2) AS total_revenue,
        COUNT(DISTINCT InvoiceNo) AS total_orders,
        COALESCE(SUM(Quantity), 0) AS total_units,
        COUNT(DISTINCT CASE WHEN CustomerID != 'GUEST' THEN CustomerID END) AS unique_customers,
        CASE
            WHEN COUNT(DISTINCT InvoiceNo) > 0
            THEN ROUND(SUM(LineTotal) / COUNT(DISTINCT InvoiceNo), 2)
            ELSE 0
        END AS avg_order_value
    FROM transactions
    WHERE {where_sql}
    """
    return run_query(db_path, sql, params)


def q02_monthly_revenue(
    db_path: Union[str, Path],
    country: str | None = None,
) -> pd.DataFrame:
    """2. Monthly revenue and order count grouped by YearMonth."""
    where_sql, params = _build_tx_filter(country=country)
    sql = f"""
    SELECT
        YearMonth,
        ROUND(SUM(LineTotal), 2) AS monthly_revenue,
        COUNT(DISTINCT InvoiceNo) AS orders_count,
        SUM(Quantity) AS units_sold
    FROM transactions
    WHERE {where_sql}
    GROUP BY YearMonth
    ORDER BY YearMonth ASC
    """
    return run_query(db_path, sql, params)


def q03_top_selling_products(
    db_path: Union[str, Path],
    limit: int = 10,
    country: str | None = None,
) -> pd.DataFrame:
    """3. Top-selling products ranked by total units sold."""
    where_sql, params = _build_tx_filter(country=country)
    params.append(int(limit))
    sql = f"""
    SELECT
        StockCode,
        Description,
        SUM(Quantity) AS total_units_sold,
        ROUND(SUM(LineTotal), 2) AS total_revenue,
        COUNT(DISTINCT InvoiceNo) AS order_count
    FROM transactions
    WHERE {where_sql}
    GROUP BY StockCode, Description
    ORDER BY total_units_sold DESC, total_revenue DESC
    LIMIT ?
    """
    return run_query(db_path, sql, params)


def q04_highest_revenue_products(
    db_path: Union[str, Path],
    limit: int = 10,
    country: str | None = None,
) -> pd.DataFrame:
    """4. Highest-revenue products ranked by LineTotal."""
    where_sql, params = _build_tx_filter(country=country)
    params.append(int(limit))
    sql = f"""
    SELECT
        StockCode,
        Description,
        ROUND(SUM(LineTotal), 2) AS total_revenue,
        SUM(Quantity) AS total_units_sold,
        COUNT(DISTINCT InvoiceNo) AS order_count
    FROM transactions
    WHERE {where_sql}
    GROUP BY StockCode, Description
    ORDER BY total_revenue DESC, total_units_sold DESC
    LIMIT ?
    """
    return run_query(db_path, sql, params)


def q05_highest_spending_customers(
    db_path: Union[str, Path],
    limit: int = 10,
) -> pd.DataFrame:
    """5. Highest-spending identified customers ranked by total spend."""
    sql = """
    SELECT
        CustomerID,
        Country,
        ROUND(SUM(LineTotal), 2) AS total_spend,
        COUNT(DISTINCT InvoiceNo) AS total_orders,
        SUM(Quantity) AS total_units
    FROM transactions
    WHERE CustomerID != 'GUEST'
    GROUP BY CustomerID
    ORDER BY total_spend DESC
    LIMIT ?
    """
    return run_query(db_path, sql, (int(limit),))


def q06_customer_purchase_frequency(db_path: Union[str, Path]) -> pd.DataFrame:
    """6. Customer purchase frequency distribution."""
    sql = """
    WITH customer_orders AS (
        SELECT
            CustomerID,
            COUNT(DISTINCT InvoiceNo) AS order_count,
            SUM(LineTotal) AS customer_spend
        FROM transactions
        WHERE CustomerID != 'GUEST'
        GROUP BY CustomerID
    )
    SELECT
        order_count,
        COUNT(*) AS customer_count,
        ROUND(SUM(customer_spend), 2) AS total_revenue
    FROM customer_orders
    GROUP BY order_count
    ORDER BY order_count ASC
    """
    return run_query(db_path, sql)


def q07_country_wise_sales(
    db_path: Union[str, Path],
    limit: int = 20,
) -> pd.DataFrame:
    """7. Country-wise revenue, orders, units and unique customers."""
    sql = """
    SELECT
        Country,
        ROUND(SUM(LineTotal), 2) AS total_revenue,
        COUNT(DISTINCT InvoiceNo) AS total_orders,
        SUM(Quantity) AS total_units,
        COUNT(DISTINCT CASE WHEN CustomerID != 'GUEST' THEN CustomerID END) AS unique_customers
    FROM transactions
    GROUP BY Country
    ORDER BY total_revenue DESC
    LIMIT ?
    """
    return run_query(db_path, sql, (int(limit),))


def q08_repeat_customer_analysis(db_path: Union[str, Path]) -> pd.DataFrame:
    """8. Repeat vs. one-time customer counts and revenue contribution."""
    sql = """
    SELECT
        customer_type,
        COUNT(*) AS customer_count,
        ROUND(SUM(total_spend), 2) AS revenue_contribution
    FROM (
        SELECT
            CustomerID,
            COUNT(DISTINCT InvoiceNo) AS orders_cnt,
            SUM(LineTotal) AS total_spend,
            CASE
                WHEN COUNT(DISTINCT InvoiceNo) > 1 THEN 'Repeat Customer'
                ELSE 'One-Time Customer'
            END AS customer_type
        FROM transactions
        WHERE CustomerID != 'GUEST'
        GROUP BY CustomerID
    ) sub
    GROUP BY customer_type
    ORDER BY revenue_contribution DESC
    """
    return run_query(db_path, sql)


def q09_returns_and_cancellations(db_path: Union[str, Path]) -> pd.DataFrame:
    """9. Summary of returns and cancelled invoices without double-counting."""
    sql = """
    SELECT
        CASE WHEN is_cancelled_invoice = 1 THEN 'Cancelled Invoice' ELSE 'Return Entry' END AS record_type,
        COUNT(*) AS line_items,
        COUNT(DISTINCT InvoiceNo) AS distinct_invoices,
        ROUND(COALESCE(SUM(CASE WHEN LineTotal < 0 THEN ABS(LineTotal) ELSE 0 END), 0), 2) AS returned_value
    FROM returns_cancellations
    GROUP BY is_cancelled_invoice
    ORDER BY returned_value DESC
    """
    return run_query(db_path, sql)


def q10_product_revenue_contribution(
    db_path: Union[str, Path],
    limit: int = 15,
) -> pd.DataFrame:
    """10. Product revenue share (%) relative to total store revenue."""
    sql = """
    WITH total_rev AS (
        SELECT COALESCE(SUM(LineTotal), 0) AS grand_total
        FROM transactions
    )
    SELECT
        t.StockCode,
        t.Description,
        ROUND(SUM(t.LineTotal), 2) AS product_revenue,
        SUM(t.Quantity) AS units_sold,
        CASE
            WHEN tr.grand_total > 0
            THEN ROUND((SUM(t.LineTotal) * 100.0) / tr.grand_total, 2)
            ELSE 0
        END AS revenue_share_pct
    FROM transactions t
    CROSS JOIN total_rev tr
    GROUP BY t.StockCode, t.Description, tr.grand_total
    ORDER BY product_revenue DESC
    LIMIT ?
    """
    return run_query(db_path, sql, (int(limit),))


# ===========================================================================
# Dashboard UI (formerly app.py)
# ===========================================================================
ensure_directories()

st.set_page_config(
    page_title="E-Commerce Sales & Revenue Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Styling and small UI helpers
# ---------------------------------------------------------------------------
def _apply_custom_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            padding: 0.85rem 1rem;
            border-radius: 0.55rem;
        }
        div[data-testid="stMetric"] label { color: #475569; font-weight: 600; }
        div[data-testid="stMetricValue"] { color: #0f172a; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plotly(fig) -> None:
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Segoe UI, Arial, sans-serif", size=13),
    )
    st.plotly_chart(fig, use_container_width=True)


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _download_csv(df: pd.DataFrame, label: str, file_name: str, key: str) -> None:
    if df is None or df.empty:
        return
    st.download_button(
        label=label,
        data=export_dataframe_to_csv(df),
        file_name=file_name,
        mime="text/csv",
        key=key,
    )


# ---------------------------------------------------------------------------
# Data source discovery and processing pipeline
# ---------------------------------------------------------------------------
def _discover_files() -> list[tuple[str, Path]]:
    """Return ``(label, path)`` pairs, checking the lightweight sample first.

    The bundled sample is listed first so a fresh checkout opens a working
    dashboard immediately; the full raw dataset stays available in the same
    dropdown.
    """
    discovered: list[tuple[str, Path]] = []
    for directory, prefix in ((SAMPLE_DIR, "sample"), (RAW_DIR, "raw")):
        if not directory.exists():
            continue
        for path in sorted(directory.iterdir()):
            if (
                path.is_file()
                and path.suffix.lower() in {".csv", ".xlsx", ".xls"}
                and not path.name.startswith(".")
            ):
                discovered.append((f"{prefix}/{path.name}", path))
    return discovered


def _run_pipeline(
    raw_df: pd.DataFrame,
    source_name: str,
    *,
    persist_outputs: bool,
) -> dict:
    """Clean, segment, persist and index a raw DataFrame."""
    clean_df, returns_df, cancelled_df, cleaning_report = clean_transactions(raw_df)
    rfm_df = score_and_segment_rfm(compute_rfm(clean_df))

    if persist_outputs:
        save_processed_data(clean_df, returns_df, cancelled_df, PROCESSED_DIR)
        db_counts = load_data_to_db(DB_PATH, clean_df, returns_df, rfm_df)
    else:
        db_counts = {"transactions_loaded": 0, "returns_loaded": 0, "rfm_loaded": 0}

    return {
        "source_name": source_name,
        "raw_df": raw_df,
        "quality_report": build_data_quality_report(raw_df, cleaning_report),
        "clean_df": clean_df,
        "returns_df": returns_df,
        "cancelled_df": cancelled_df,
        "cleaning_report": cleaning_report,
        "rfm_df": rfm_df,
        "db_counts": db_counts,
    }


@st.cache_data(show_spinner=False)
def _process_from_path(file_path_str: str, modified_at: float, persist_outputs: bool) -> dict:
    del modified_at  # part of the cache key only
    raw_df, source_name = load_raw_dataset(file_path_str)
    return _run_pipeline(raw_df, source_name, persist_outputs=persist_outputs)


@st.cache_data(show_spinner=False)
def _process_from_upload(file_hash: str, file_bytes: bytes, file_name: str, persist_outputs: bool) -> dict:
    del file_hash  # part of the cache key only
    from io import BytesIO

    raw_df, source_name = load_raw_dataset(BytesIO(file_bytes), filename=file_name)
    return _run_pipeline(raw_df, source_name, persist_outputs=persist_outputs)


def _load_bundle(
    uploaded_file,
    selected_path: Path | None,
    persist_outputs: bool,
) -> dict | None:
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
            raise DatasetValidationError(
                f"'{uploaded_file.name}' is larger than the {MAX_UPLOAD_MB} MB limit. "
                "Please split the file or raise `server.maxUploadSize`."
            )
        with st.spinner("Reading, validating, cleaning and indexing your upload..."):
            bundle = _process_from_upload(
                hashlib.sha256(file_bytes).hexdigest(),
                file_bytes,
                uploaded_file.name,
                persist_outputs,
            )
        return bundle

    if selected_path is not None:
        with st.spinner(f"Loading '{selected_path.name}'..."):
            return _process_from_path(str(selected_path), selected_path.stat().st_mtime, persist_outputs)

    return None


# ---------------------------------------------------------------------------
# Dashboard sections
# ---------------------------------------------------------------------------
def _render_kpi_row(kpis: dict) -> None:
    columns = st.columns(5)
    columns[0].metric("Gross Revenue", _money(kpis["gross_revenue"]))
    columns[1].metric("Net Revenue", _money(kpis["net_revenue"]))
    columns[2].metric("Completed Orders", f"{kpis['total_orders']:,}")
    columns[3].metric("Total Units Sold", f"{kpis['total_units']:,}")
    columns[4].metric("Avg Order Value", _money(kpis["avg_order_value"]))


def _render_executive_overview(
    clean_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    cleaning_report: dict,
) -> None:
    st.subheader("1. Executive Overview")
    kpis = compute_kpis(clean_df, returns_df)
    _render_kpi_row(kpis)

    extra = st.columns(3)
    extra[0].metric("Identified Customers", f"{kpis['unique_customers']:,}")
    extra[1].metric("Avg Item Price", _money(kpis["avg_item_price"]))
    extra[2].metric("Return Rate (% of gross)", f"{kpis['return_rate_pct']:.2f}%")

    left, right = st.columns([2, 1])
    with left:
        monthly_df = get_sales_trends(clean_df, freq="M")
        if monthly_df.empty:
            st.info("No monthly trend data is available for the selected filters.")
        else:
            fig = px.area(
                monthly_df,
                x="Period",
                y="Revenue",
                markers=True,
                title="Monthly Gross Revenue Trend",
                color_discrete_sequence=[PRIMARY_COLOR],
            )
            fig.update_layout(xaxis_title="Month", yaxis_title="Revenue", hovermode="x unified")
            _plotly(fig)

    with right:
        st.markdown("**Data Cleaning & Revenue Reconciliation**")
        st.caption(
            "Gross revenue excludes cancellations and returns. Returned value counts negative "
            "return/cancellation lines once. Net revenue = gross − returned."
        )
        reconciliation = pd.DataFrame(
            [
                {"Metric": "Raw Rows Loaded", "Value": f"{cleaning_report['initial_rows']:,}"},
                {"Metric": "Duplicates Removed", "Value": f"{cleaning_report['duplicate_rows_removed']:,}"},
                {"Metric": "Return / Cancel Rows", "Value": f"{cleaning_report['return_or_cancel_rows']:,}"},
                {"Metric": "Clean Completed Rows", "Value": f"{cleaning_report['clean_rows']:,}"},
                {"Metric": "Returned Value", "Value": _money(kpis["returned_value"])},
                {"Metric": "Net Revenue", "Value": _money(kpis["net_revenue"])},
            ]
        )
        st.dataframe(reconciliation, use_container_width=True, hide_index=True)

    _download_csv(
        clean_df,
        "Download Filtered Cleaned Transactions (CSV)",
        "filtered_cleaned_transactions.csv",
        key="dl_exec_clean",
    )


def _render_sales_analytics(clean_df: pd.DataFrame) -> None:
    st.subheader("2. Sales Analytics")
    granularity = st.radio(
        "Trend granularity",
        options=["Daily", "Monthly", "Quarterly", "Yearly"],
        horizontal=True,
    )
    freq_map = {"Daily": "D", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}
    trends_df = get_sales_trends(clean_df, freq=freq_map[granularity])

    if trends_df.empty:
        st.info("No sales trend records match the active filters.")
        return

    left, right = st.columns(2)
    with left:
        fig_rev = px.bar(
            trends_df,
            x="Period",
            y="Revenue",
            title=f"{granularity} Revenue",
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        fig_rev.update_layout(xaxis_title=granularity, yaxis_title="Revenue")
        _plotly(fig_rev)

    with right:
        growth_valid = trends_df.dropna(subset=["GrowthPct"])
        if growth_valid.empty:
            st.info("At least two periods are required to compute period-over-period growth.")
        else:
            fig_growth = px.bar(
                growth_valid,
                x="Period",
                y="GrowthPct",
                title=f"{granularity} Revenue Growth (%)",
                color_discrete_sequence=[ACCENT_COLOR],
            )
            fig_growth.update_layout(xaxis_title=granularity, yaxis_title="Growth (%)")
            _plotly(fig_growth)

    best_row = trends_df.loc[trends_df["Revenue"].idxmax()]
    worst_row = trends_df.loc[trends_df["Revenue"].idxmin()]
    first, second = st.columns(2)
    first.metric("Highest Revenue Period", str(best_row["Period"]), _money(best_row["Revenue"]))
    second.metric("Lowest Revenue Period", str(worst_row["Period"]), _money(worst_row["Revenue"]))

    st.dataframe(trends_df, use_container_width=True, hide_index=True)
    _download_csv(
        trends_df,
        f"Download {granularity} Sales Trends (CSV)",
        f"sales_trends_{freq_map[granularity].lower()}.csv",
        key="dl_sales_trends",
    )


def _render_product_analytics(clean_df: pd.DataFrame) -> None:
    st.subheader("3. Product Analytics")
    top_n = st.slider(
        "Number of top / bottom products to display",
        min_value=5,
        max_value=25,
        value=10,
        step=1,
    )
    products = get_product_analysis(clean_df, top_n=top_n)

    if products["all_products"].empty:
        st.info("No product records are available for the selected filters.")
        return

    left, right = st.columns(2)
    with left:
        fig_top_rev = px.bar(
            products["top_by_revenue"].sort_values("Revenue"),
            x="Revenue",
            y="Description",
            orientation="h",
            title=f"Top {top_n} Products by Revenue",
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        fig_top_rev.update_layout(xaxis_title="Revenue", yaxis_title="Product")
        _plotly(fig_top_rev)

    with right:
        fig_top_qty = px.bar(
            products["top_by_quantity"].sort_values("UnitsSold"),
            x="UnitsSold",
            y="Description",
            orientation="h",
            title=f"Top {top_n} Products by Units Sold",
            color_discrete_sequence=[ACCENT_COLOR],
        )
        fig_top_qty.update_layout(xaxis_title="Units Sold", yaxis_title="Product")
        _plotly(fig_top_qty)

    st.markdown("**Product Revenue Contribution & Cumulative Share**")
    st.dataframe(products["all_products"].head(top_n * 2), use_container_width=True, hide_index=True)

    st.markdown(f"**Lowest {top_n} Products by Revenue (Filtered Selection)**")
    st.dataframe(products["bottom_by_revenue"], use_container_width=True, hide_index=True)

    _download_csv(
        products["all_products"],
        "Download Product Performance Summary (CSV)",
        "product_performance.csv",
        key="dl_products",
    )


def _render_customer_analytics(clean_df: pd.DataFrame, rfm_df: pd.DataFrame) -> None:
    st.subheader("4. Customer Analytics & RFM Segmentation")
    customer_info = get_customer_analysis(clean_df)

    columns = st.columns(3)
    columns[0].metric("Identified Customers", f"{len(rfm_df):,}")
    columns[1].metric("Repeat Customers (>1 Order)", f"{customer_info['repeat_customers_count']:,}")
    columns[2].metric("One-Time Customers (1 Order)", f"{customer_info['one_time_customers_count']:,}")

    left, right = st.columns(2)
    with left:
        if customer_info["repeat_summary"].empty:
            st.info("No identified customer order data in the current selection.")
        else:
            fig_repeat = px.bar(
                customer_info["repeat_summary"],
                x="CustomerType",
                y="Revenue",
                text="RevenuePct",
                title="Revenue by Repeat vs. One-Time Customers",
                color="CustomerType",
                color_discrete_sequence=[PRIMARY_COLOR, ACCENT_COLOR],
            )
            fig_repeat.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_repeat.update_layout(xaxis_title="Customer Type", yaxis_title="Revenue", showlegend=False)
            _plotly(fig_repeat)

    with right:
        if customer_info["frequency_dist"].empty:
            st.info("No customer frequency distribution is available.")
        else:
            frequency = customer_info["frequency_dist"].copy()
            frequency["OrderBucket"] = frequency["OrderCount"].apply(
                lambda count: str(count) if count < 10 else "10+"
            )
            grouped = (
                frequency.groupby("OrderBucket", as_index=False)["Customers"]
                .sum()
                .sort_values("OrderBucket", key=lambda s: s.map(lambda v: 10 if v == "10+" else int(v)))
            )
            fig_freq = px.bar(
                grouped,
                x="OrderBucket",
                y="Customers",
                title="Customer Order Frequency Distribution",
                color_discrete_sequence=[PRIMARY_COLOR],
            )
            fig_freq.update_layout(xaxis_title="Number of Orders", yaxis_title="Customers")
            _plotly(fig_freq)

    st.markdown("**RFM Customer Segments**")
    if rfm_df is None or rfm_df.empty:
        st.info("RFM segmentation requires identified CustomerIDs in the dataset.")
        return

    segment_summary = get_segment_summary(rfm_df)
    left, right = st.columns(2)
    with left:
        fig_seg_count = px.bar(
            segment_summary,
            x="Segment",
            y="Customers",
            title="Customers per RFM Segment",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_seg_count.update_layout(xaxis_title="Segment", yaxis_title="Customers", showlegend=False)
        _plotly(fig_seg_count)

    with right:
        fig_seg_revenue = px.bar(
            segment_summary,
            x="Segment",
            y="TotalRevenue",
            title="Revenue per RFM Segment",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_seg_revenue.update_layout(xaxis_title="Segment", yaxis_title="Total Revenue", showlegend=False)
        _plotly(fig_seg_revenue)

    st.dataframe(segment_summary, use_container_width=True, hide_index=True)

    st.markdown("**Top Spending Customers**")
    st.dataframe(customer_info["top_customers"], use_container_width=True, hide_index=True)

    _download_csv(
        rfm_df,
        "Download Customer RFM Segments (CSV)",
        "customer_rfm_segments.csv",
        key="dl_rfm",
    )


def _render_geographical_analytics(clean_df: pd.DataFrame) -> None:
    st.subheader("5. Geographical Analytics")
    geo_df = get_geographical_analysis(clean_df)
    if geo_df.empty:
        st.info("No country-level sales records match the current filters.")
        return

    top_countries = geo_df.head(15)
    left, right = st.columns(2)
    with left:
        fig_country_revenue = px.bar(
            top_countries.sort_values("Revenue"),
            x="Revenue",
            y="Country",
            orientation="h",
            title="Top 15 Countries by Revenue",
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        fig_country_revenue.update_layout(xaxis_title="Revenue", yaxis_title="Country")
        _plotly(fig_country_revenue)

    with right:
        fig_country_orders = px.bar(
            top_countries.sort_values("Orders"),
            x="Orders",
            y="Country",
            orientation="h",
            title="Top 15 Countries by Completed Orders",
            color_discrete_sequence=[ACCENT_COLOR],
        )
        fig_country_orders.update_layout(xaxis_title="Orders", yaxis_title="Country")
        _plotly(fig_country_orders)

    st.dataframe(geo_df, use_container_width=True, hide_index=True)
    _download_csv(
        geo_df,
        "Download Country Performance (CSV)",
        "country_sales_performance.csv",
        key="dl_geo",
    )


def _render_returns_analytics(returns_df: pd.DataFrame, cancelled_df: pd.DataFrame) -> None:
    st.subheader("6. Returns and Cancellations")
    returns = get_returns_analysis(returns_df, cancelled_df)

    columns = st.columns(4)
    columns[0].metric("Return / Cancel Line Items", f"{returns['total_return_rows']:,}")
    columns[1].metric("Distinct Return Invoices", f"{returns['distinct_return_invoices']:,}")
    columns[2].metric("Cancelled Invoices", f"{returns['distinct_cancelled_invoices']:,}")
    columns[3].metric("Total Returned Value", _money(returns["total_returned_value"]))

    if returns["total_return_rows"] == 0:
        st.info("No return or cancelled invoice records were found for the current filters.")
        return

    left, right = st.columns(2)
    with left:
        if not returns["monthly_returns"].empty:
            fig_monthly = px.bar(
                returns["monthly_returns"],
                x="YearMonth",
                y="ReturnedValue",
                title="Monthly Returned Value",
                color_discrete_sequence=[PRIMARY_COLOR],
            )
            fig_monthly.update_layout(xaxis_title="Month", yaxis_title="Returned Value")
            _plotly(fig_monthly)

    with right:
        if not returns["top_returned_products"].empty:
            fig_returned = px.bar(
                returns["top_returned_products"].sort_values("ReturnedValue"),
                x="ReturnedValue",
                y="Description",
                orientation="h",
                title="Top Returned Products by Value",
                color_discrete_sequence=[PRIMARY_COLOR],
            )
            fig_returned.update_layout(xaxis_title="Returned Value", yaxis_title="Product")
            _plotly(fig_returned)

    st.markdown("**Return & Cancellation Records (first 200 rows)**")
    st.dataframe(returns_df.head(200), use_container_width=True, hide_index=True)
    st.caption("Negative quantities indicate returned units; invoice numbers starting with 'C' are cancellations.")
    _download_csv(
        returns_df,
        "Download Returns & Cancellations (CSV)",
        "returns_and_cancellations.csv",
        key="dl_returns",
    )


def _render_business_insights(
    clean_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    rfm_df: pd.DataFrame,
) -> None:
    st.subheader("7. Business Insights & Recommendations")
    insights = generate_business_insights(clean_df, returns_df, rfm_df)

    st.markdown("### Key Analytical Findings")
    for item in insights["key_findings"]:
        st.write(f"- {item}")

    st.markdown("### Growth Opportunities")
    for item in insights["growth_opportunities"]:
        st.write(f"- {item}")

    st.markdown("### Retention & Product Actions")
    for item in insights["retention_and_product_actions"]:
        st.write(f"- {item}")

    st.markdown("### Segment-Level Playbook")
    recommendations = get_segment_recommendations()
    st.dataframe(
        pd.DataFrame(
            [{"RFM Segment": segment, "Recommended Action": action} for segment, action in recommendations.items()]
        ),
        use_container_width=True,
        hide_index=True,
    )

    report_lines = [
        "E-COMMERCE ANALYTICS - SUMMARY INSIGHTS",
        "=====================================",
        "",
        "KEY FINDINGS:",
        *[f"- {item}" for item in insights["key_findings"]],
        "",
        "GROWTH OPPORTUNITIES:",
        *[f"- {item}" for item in insights["growth_opportunities"]],
        "",
        "RETENTION & PRODUCT ACTIONS:",
        *[f"- {item}" for item in insights["retention_and_product_actions"]],
    ]
    st.download_button(
        label="Download Insights Summary (TXT)",
        data="\n".join(report_lines).encode("utf-8"),
        file_name="business_insights_summary.txt",
        mime="text/plain",
        key="dl_insights",
    )


def _render_data_quality(bundle: dict) -> None:
    st.subheader("8. Dataset & Data Quality")
    raw_df = bundle["raw_df"]
    report = bundle["cleaning_report"]

    columns = st.columns(4)
    columns[0].metric("Source", bundle["source_name"])
    columns[1].metric("Raw Rows", f"{len(raw_df):,}")
    columns[2].metric("Clean Rows", f"{report['clean_rows']:,}")
    columns[3].metric("Clean Invoices", f"{report['clean_invoices']:,}")

    st.markdown("**Required column check**")
    found = set(raw_df.columns)
    check = pd.DataFrame(
        [
            {
                "Required Column": column,
                "Status": "Present" if column in found else "Missing",
            }
            for column in REQUIRED_COLUMNS
        ]
    )
    st.dataframe(check, use_container_width=True, hide_index=True)

    st.markdown("**Column profile (raw data)**")
    st.dataframe(bundle["quality_report"], use_container_width=True, hide_index=True)

    st.markdown("**Cleaning audit**")
    audit = pd.DataFrame(
        [
            {"Step": "Rows in raw file", "Rows": report["initial_rows"]},
            {"Step": "Exact duplicates removed", "Rows": report["duplicate_rows_removed"]},
            {"Step": "Invalid / missing dates removed", "Rows": report["invalid_date_rows_removed"]},
            {"Step": "Non-numeric quantity or price removed", "Rows": report["non_numeric_qty_price_removed"]},
            {"Step": "Returns / cancellations separated", "Rows": report["return_or_cancel_rows"]},
            {"Step": "Zero-price completed rows excluded", "Rows": report["invalid_price_rows_excluded"]},
            {"Step": "Zero-quantity completed rows excluded", "Rows": report["zero_qty_rows_excluded"]},
            {"Step": "Final completed sales rows", "Rows": report["clean_rows"]},
        ]
    )
    st.dataframe(audit, use_container_width=True, hide_index=True)

    if report["date_min"] and report["date_max"]:
        st.caption(f"Transaction window: {report['date_min'][:10]} → {report['date_max'][:10]}")

    st.markdown("**Raw data preview (first 200 rows)**")
    st.dataframe(raw_df.head(200), use_container_width=True, hide_index=True)

    st.markdown("**SQLite cache status**")
    counts = get_table_counts(DB_PATH) if DB_PATH.exists() else {}
    if counts:
        st.dataframe(
            pd.DataFrame(
                [{"Table": table, "Rows": rows} for table, rows in counts.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Database: `{DB_PATH}`")
    else:
        st.caption("No SQLite cache yet — it is created when a dataset is processed.")

    template = pd.DataFrame(columns=REQUIRED_COLUMNS)
    st.download_button(
        label="Download CSV Template (required columns)",
        data=export_dataframe_to_csv(template),
        file_name="online_retail_template.csv",
        mime="text/csv",
        key="dl_template",
    )


def _render_sql_explorer() -> None:
    if not DB_PATH.exists():
        st.caption("The SQLite database is created once a dataset is loaded.")
        return

    with st.expander("SQLite Query Verification (10 analytical queries)", expanded=False):
        query_choice = st.selectbox(
            "Select a SQL query",
            options=[
                "1. Total Revenue & KPIs",
                "2. Monthly Revenue",
                "3. Top-Selling Products",
                "4. Highest-Revenue Products",
                "5. Highest-Spending Customers",
                "6. Customer Purchase Frequency",
                "7. Country-Wise Sales",
                "8. Repeat Customer Analysis",
                "9. Returns & Cancellations",
                "10. Product Revenue Contribution",
            ],
        )
        dispatch = {
            "1. Total Revenue & KPIs": lambda: q01_total_revenue(DB_PATH),
            "2. Monthly Revenue": lambda: q02_monthly_revenue(DB_PATH),
            "3. Top-Selling Products": lambda: q03_top_selling_products(DB_PATH, limit=10),
            "4. Highest-Revenue Products": lambda: q04_highest_revenue_products(DB_PATH, limit=10),
            "5. Highest-Spending Customers": lambda: q05_highest_spending_customers(DB_PATH, limit=10),
            "6. Customer Purchase Frequency": lambda: q06_customer_purchase_frequency(DB_PATH),
            "7. Country-Wise Sales": lambda: q07_country_wise_sales(DB_PATH, limit=15),
            "8. Repeat Customer Analysis": lambda: q08_repeat_customer_analysis(DB_PATH),
            "9. Returns & Cancellations": lambda: q09_returns_and_cancellations(DB_PATH),
            "10. Product Revenue Contribution": lambda: q10_product_revenue_contribution(DB_PATH, limit=15),
        }
        st.dataframe(dispatch[query_choice](), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
def _render_sidebar() -> tuple[object, Path | None, bool, bool]:
    st.sidebar.header("1. Dataset Source")

    uploaded_file = st.sidebar.file_uploader(
        "Upload your sales file (.csv, .xlsx, .xls)",
        type=["csv", "xlsx", "xls"],
        help=(
            "Required columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, "
            "UnitPrice, CustomerID, Country. Common aliases such as 'Invoice', 'SKU', "
            "'Price' and 'Order Date' are mapped automatically."
        ),
    )

    files = _discover_files()
    selected_path: Path | None = None
    if files:
        labels = ["— Select a local file —"] + [label for label, _ in files]
        chosen = st.sidebar.selectbox("Or use a file from the project", options=labels, index=1)
        if chosen != labels[0]:
            selected_path = dict(files)[chosen]
    else:
        st.sidebar.caption("No local files found in `data/raw/` or `data/sample/`.")

    persist_outputs = st.sidebar.checkbox(
        "Persist processed CSVs + SQLite cache",
        value=True,
        help="Writes cleaned data to data/processed/ and reports/ecommerce_analytics.db.",
    )
    save_upload = st.sidebar.checkbox(
        "Save uploads to data/raw/",
        value=False,
        help="Keeps a timestamped copy of each uploaded file for reproducibility.",
    )

    st.sidebar.markdown("---")
    if st.sidebar.button("Clear cache & reload", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    with st.sidebar.expander("Upload requirements"):
        st.markdown(
            "- Formats: **CSV, XLSX, XLS**\n"
            f"- Max size: **{MAX_UPLOAD_MB} MB**\n"
            "- One row per invoice line\n"
            "- Required columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, "
            "`InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`\n"
            "- Missing `CustomerID` values are kept as `GUEST` (excluded from RFM)."
        )

    return uploaded_file, selected_path, persist_outputs, save_upload


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    _apply_custom_css()
    st.title("E-Commerce Sales & Revenue Analytics")
    st.caption(
        "Upload a transaction file and explore revenue, products, customers, RFM segments, "
        "geography, returns and business insights — Python · Pandas · SQLite · Plotly."
    )

    uploaded_file, selected_path, persist_outputs, save_upload = _render_sidebar()

    if uploaded_file is not None and save_upload:
        # Streamlit reruns the script on every interaction; save each unique
        # upload once per session rather than on every rerun.
        file_digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        if st.session_state.get("saved_upload_digest") != file_digest:
            saved_path = persist_uploaded_file(uploaded_file.getvalue(), uploaded_file.name, RAW_DIR)
            st.session_state["saved_upload_digest"] = file_digest
            st.session_state["saved_upload_name"] = saved_path.name
        if st.session_state.get("saved_upload_name"):
            st.sidebar.caption(f"Saved upload to `{st.session_state['saved_upload_name']}`")

    try:
        bundle = _load_bundle(uploaded_file, selected_path, persist_outputs)
    except DatasetValidationError as exc:
        st.error(f"Dataset validation failed: {exc}")
        st.info(
            "Check that your file has the required columns and is a valid CSV/XLSX file. "
            "You can download a template from the **Dataset & Data Quality** tab after loading any dataset."
        )
        st.stop()
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Unexpected error while processing the dataset: {exc}")
        st.stop()

    if bundle is None:
        st.info(
            "**No dataset loaded yet.** Upload a `.csv`, `.xlsx`, or `.xls` file in the sidebar, "
            "or place one in `data/raw/` (and press *Clear cache & reload*)."
        )
        st.markdown(
            "**Required columns:** `InvoiceNo`, `StockCode`, `Description`, `Quantity`, "
            "`InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`."
        )
        st.markdown(
            "Tip: a ready-to-use sample file is bundled at `data/sample/sample_online_retail.csv` "
            "if you want to see the dashboard immediately."
        )
        st.stop()

    clean_all = bundle["clean_df"]
    returns_all = bundle["returns_df"]
    cancelled_all = bundle["cancelled_df"]
    cleaning_report = bundle["cleaning_report"]
    rfm_all = bundle["rfm_df"]

    st.sidebar.success(f"Active source: {bundle['source_name']}")
    st.sidebar.caption(
        f"{len(bundle['raw_df']):,} raw rows → {len(clean_all):,} clean rows · "
        f"{len(rfm_all):,} identified customers"
    )

    st.sidebar.header("2. Interactive Filters")

    if clean_all.empty:
        st.warning(
            "The dataset loaded, but no valid positive-quantity completed sales rows remained after cleaning."
        )
        _render_data_quality(bundle)
        _render_returns_analytics(returns_all, cancelled_all)
        st.stop()

    min_date = pd.to_datetime(clean_all["InvoiceDate"]).min().date()
    max_date = pd.to_datetime(clean_all["InvoiceDate"]).max().date()

    date_range = st.sidebar.date_input(
        "Invoice date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range
    elif isinstance(date_range, (tuple, list)) and len(date_range) == 1:
        start_date = end_date = date_range[0]
    else:
        start_date, end_date = min_date, max_date

    all_countries = sorted(clean_all["Country"].dropna().astype(str).unique().tolist())
    selected_countries = st.sidebar.multiselect("Country", options=all_countries, default=[])

    top_products = (
        clean_all.groupby("Description")["LineTotal"]
        .sum()
        .sort_values(ascending=False)
        .head(200)
        .index.astype(str)
        .tolist()
    )
    selected_products = st.sidebar.multiselect(
        "Product (top 200 by revenue)",
        options=top_products,
        default=[],
        help="Use the search box below to filter products outside this shortlist.",
    )
    search_query = st.sidebar.text_input(
        "Search invoice / StockCode / description",
        value="",
        placeholder="e.g. 85123A, lantern, Germany",
    )

    filter_kwargs = dict(
        start_date=start_date,
        end_date=end_date,
        countries=selected_countries or None,
        products=selected_products or None,
        search_text=search_query or None,
    )

    filtered_clean = filter_transactions(clean_all, **filter_kwargs)
    filtered_returns = filter_transactions(returns_all, **filter_kwargs)
    filtered_cancelled = filter_transactions(cancelled_all, **filter_kwargs)

    if filtered_clean.empty:
        st.warning("No completed sales rows match the active filter combination. Please reset one or more filters.")
        st.stop()

    filtered_rfm = score_and_segment_rfm(compute_rfm(filtered_clean))

    st.caption(
        f"Showing **{len(filtered_clean):,}** completed line items · "
        f"**{filtered_clean['InvoiceNo'].nunique():,}** invoices · "
        f"{start_date} → {end_date}"
    )

    tabs = st.tabs(
        [
            "Executive Overview",
            "Sales Analytics",
            "Product Analytics",
            "Customer Analytics",
            "Geographical Analytics",
            "Returns & Cancellations",
            "Business Insights",
            "Dataset & Data Quality",
        ]
    )

    with tabs[0]:
        _render_executive_overview(filtered_clean, filtered_returns, cleaning_report)
    with tabs[1]:
        _render_sales_analytics(filtered_clean)
    with tabs[2]:
        _render_product_analytics(filtered_clean)
    with tabs[3]:
        _render_customer_analytics(filtered_clean, filtered_rfm)
    with tabs[4]:
        _render_geographical_analytics(filtered_clean)
    with tabs[5]:
        _render_returns_analytics(filtered_returns, filtered_cancelled)
    with tabs[6]:
        _render_business_insights(filtered_clean, filtered_returns, filtered_rfm)
    with tabs[7]:
        _render_data_quality(bundle)

    _render_sql_explorer()


if __name__ == "__main__":
    main()
