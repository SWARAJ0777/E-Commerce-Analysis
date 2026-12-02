"""Data loading, validation, cleaning and export utilities.

The loader is deliberately forgiving about *how* a file is delivered (path or
in-memory upload) and *how* its columns are named, while still refusing data
that cannot support the dashboard (missing columns, zero rows, unreadable
files). Every validation failure raises :class:`DatasetValidationError` with a
message that is safe to show directly to an end user in Streamlit.
"""

from __future__ import annotations

import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Union

import numpy as np
import pandas as pd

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
