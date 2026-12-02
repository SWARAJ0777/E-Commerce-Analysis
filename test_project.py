"""Automated pytest suite: loading/upload, cleaning, EDA, RFM and SQLite."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from src.analysis import (
    compute_kpis,
    filter_transactions,
    generate_business_insights,
    get_customer_analysis,
    get_geographical_analysis,
    get_product_analysis,
    get_returns_analysis,
    get_sales_trends,
)
from src.customer_segmentation import (
    SEGMENT_ORDER,
    compute_rfm,
    get_segment_summary,
    score_and_segment_rfm,
)
from src.data_processing import (
    REQUIRED_COLUMNS,
    DatasetValidationError,
    build_data_quality_report,
    clean_transactions,
    export_dataframe_to_csv,
    load_raw_dataset,
    persist_uploaded_file,
)
from src.database import (
    get_table_counts,
    load_data_to_db,
    q01_total_revenue,
    q02_monthly_revenue,
    q03_top_selling_products,
    q04_highest_revenue_products,
    q05_highest_spending_customers,
    q06_customer_purchase_frequency,
    q07_country_wise_sales,
    q08_repeat_customer_analysis,
    q09_returns_and_cancellations,
    q10_product_revenue_contribution,
    run_query,
)


# ---------------------------------------------------------------------------
# Loading and uploading
# ---------------------------------------------------------------------------
def test_load_csv_by_path(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    csv_path = tmp_path / "sample.csv"
    sample_raw_df.to_csv(csv_path, index=False)

    loaded, name = load_raw_dataset(csv_path)
    assert name == "sample.csv"
    assert len(loaded) == len(sample_raw_df)
    assert list(loaded.columns) == REQUIRED_COLUMNS


def test_load_excel_by_path(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    xlsx_path = tmp_path / "sample.xlsx"
    sample_raw_df.to_excel(xlsx_path, index=False, engine="openpyxl")

    loaded, name = load_raw_dataset(xlsx_path)
    assert name == "sample.xlsx"
    assert len(loaded) == len(sample_raw_df)
    # Identifiers stay strings even when Excel stored them as numbers.
    assert loaded["InvoiceNo"].iloc[0] == "536365"


def test_upload_via_bytesio_aliases_semicolon_and_cp1252() -> None:
    """An end-user upload with friendly headers, ';' delimiter and cp1252 text."""
    content = (
        "Invoice;SKU;Description;Qty;Order Date;Price;Customer;Region\n"
        "1001;A1;Café Mug;2;2024-03-01 09:00;5.50;42;Germany\n"
        "1002;A2;Tea Pot;1;2024-03-02 10:00;9.99;43;France\n"
    ).encode("cp1252")

    loaded, name = load_raw_dataset(BytesIO(content), filename="my upload.csv")

    assert name == "my upload.csv"
    assert list(loaded.columns) == REQUIRED_COLUMNS
    assert len(loaded) == 2
    assert loaded["Description"].iloc[0] == "Café Mug"

    clean_df, _, _, report = clean_transactions(loaded)
    assert report["clean_rows"] == 2
    assert clean_df["CustomerID"].tolist() == ["42", "43"]


def test_upload_validation_errors() -> None:
    with pytest.raises(DatasetValidationError):
        load_raw_dataset(BytesIO(b""), filename="empty.csv")

    with pytest.raises(DatasetValidationError):
        load_raw_dataset(BytesIO(b'{"a": 1}'), filename="data.json")

    with pytest.raises(DatasetValidationError):
        load_raw_dataset(BytesIO(b"InvoiceNo,Quantity\n100,2\n"), filename="missing.csv")

    with pytest.raises(DatasetValidationError):
        load_raw_dataset(Path("does_not_exist.csv"))


def test_upload_file_is_persisted_with_safe_name(tmp_path: Path) -> None:
    saved = persist_uploaded_file(b"InvoiceNo,Quantity\n1,2\n", "My Retail File.CSV", tmp_path)
    assert saved.exists()
    assert saved.suffix == ".csv"
    assert saved.name.startswith("My_Retail_File_")


# ---------------------------------------------------------------------------
# Cleaning and revenue reconciliation
# ---------------------------------------------------------------------------
def test_cleaning_revenue_returns_and_cancellations(sample_raw_df: pd.DataFrame) -> None:
    clean_df, returns_df, cancelled_df, report = clean_transactions(sample_raw_df)

    assert report["duplicate_rows_removed"] == 1
    assert report["clean_rows"] == 3
    assert report["cancelled_invoice_rows"] == 1
    assert len(returns_df) == 1
    assert len(cancelled_df) == 1

    # Gross: (6 * 2.55) + (2 * 12.75) + (4 * 2.55) = 51.00
    assert report["gross_revenue"] == pytest.approx(51.00)
    assert report["returned_value"] == pytest.approx(5.10)
    assert report["net_revenue"] == pytest.approx(45.90)

    kpis = compute_kpis(clean_df, returns_df)
    assert kpis["total_orders"] == 3
    assert kpis["total_units"] == 12
    assert kpis["unique_customers"] == 2
    assert kpis["avg_order_value"] == pytest.approx(17.00)
    assert kpis["return_rate_pct"] == pytest.approx(10.00)


def test_guest_customers_are_flagged_not_dropped(guest_raw_df: pd.DataFrame) -> None:
    clean_df, _, _, report = clean_transactions(guest_raw_df)

    assert report["clean_rows"] == 3
    assert report["guest_transactions_in_clean"] == 2
    assert set(clean_df.loc[~clean_df["has_customer_id"], "CustomerID"]) == {"GUEST"}

    kpis = compute_kpis(clean_df)
    assert kpis["unique_customers"] == 1
    assert kpis["gross_revenue"] == pytest.approx(45.00)


def test_positive_quantity_cancellation_does_not_reduce_revenue() -> None:
    """A 'C' invoice with a positive quantity must not become negative revenue."""
    raw = pd.DataFrame(
        [
            {
                "InvoiceNo": "C999",
                "StockCode": "A1",
                "Description": "ODD CANCELLATION",
                "Quantity": 3,
                "InvoiceDate": "2024-04-01",
                "UnitPrice": 2.0,
                "CustomerID": 1,
                "Country": "UK",
            }
        ]
    )
    clean_df, returns_df, cancelled_df, report = clean_transactions(raw)

    assert clean_df.empty
    assert len(returns_df) == 1
    assert len(cancelled_df) == 1
    assert report["returned_value"] == 0.0
    assert returns_df["ReturnAmount"].iloc[0] == 0.0


def test_data_quality_report_shape(sample_raw_df: pd.DataFrame) -> None:
    _, _, _, report = clean_transactions(sample_raw_df)
    quality = build_data_quality_report(sample_raw_df, report)

    assert list(quality.columns) == ["Column", "Non-Null", "Missing", "Missing %", "Unique", "Sample"]
    assert len(quality) == len(sample_raw_df.columns)
    assert quality.loc[quality["Column"] == "CustomerID", "Missing"].iloc[0] == 0


# ---------------------------------------------------------------------------
# RFM
# ---------------------------------------------------------------------------
def test_rfm_segmentation_and_small_dataset_safety(sample_raw_df: pd.DataFrame) -> None:
    clean_df, _, _, _ = clean_transactions(sample_raw_df)
    segmented = score_and_segment_rfm(compute_rfm(clean_df))

    assert set(segmented["CustomerID"]) == {"17850", "12583"}
    for column in ("R_Score", "F_Score", "M_Score"):
        assert segmented[column].between(1, 5).all()

    summary = get_segment_summary(segmented)
    assert int(summary["Customers"].sum()) == 2
    assert float(summary["TotalRevenue"].sum()) == pytest.approx(51.00)
    assert set(summary["Segment"]).issubset(set(SEGMENT_ORDER))

    single = score_and_segment_rfm(compute_rfm(clean_df[clean_df["CustomerID"] == "17850"]))
    assert len(single) == 1
    assert single["R_Score"].iloc[0] == 3  # neutral score for a single customer


def test_rfm_excludes_guests(guest_raw_df: pd.DataFrame) -> None:
    clean_df, _, _, _ = clean_transactions(guest_raw_df)
    rfm = compute_rfm(clean_df)

    assert rfm["CustomerID"].tolist() == ["9001"]
    assert rfm["Monetary"].iloc[0] == pytest.approx(20.00)


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
def test_sales_trends_all_granularities(sample_raw_df: pd.DataFrame) -> None:
    clean_df, _, _, _ = clean_transactions(sample_raw_df)

    assert list(get_sales_trends(clean_df, freq="M")["Period"]) == ["2024-01", "2024-02"]
    assert len(get_sales_trends(clean_df, freq="D")) == 3
    assert list(get_sales_trends(clean_df, freq="Q")["Period"]) == ["2024Q1"]
    assert list(get_sales_trends(clean_df, freq="Y")["Period"]) == ["2024"]

    monthly = get_sales_trends(clean_df, freq="M")
    assert monthly["GrowthPct"].iloc[0] != monthly["GrowthPct"].iloc[0]  # NaN for first period


def test_product_analysis_handles_revenue_ties(sample_raw_df: pd.DataFrame) -> None:
    clean_df, _, _, _ = clean_transactions(sample_raw_df)
    products = get_product_analysis(clean_df, top_n=2)

    assert products["all_products"]["Revenue"].sum() == pytest.approx(51.00)
    # Two products tie at 25.50 each; assert the tie deterministically.
    top_two = set(products["top_by_revenue"].head(2)["Description"])
    assert top_two == {"REGENCY CAKESTAND 3 TIER", "WHITE HANGING HEART T-LIGHT HOLDER"}
    assert products["top_by_revenue"]["Revenue"].iloc[0] == pytest.approx(25.50)
    assert products["top_by_revenue"]["RevenueSharePct"].sum() == pytest.approx(100.00, abs=0.01)


def test_customer_geography_and_insights(sample_raw_df: pd.DataFrame) -> None:
    clean_df, returns_df, _, _ = clean_transactions(sample_raw_df)

    customers = get_customer_analysis(clean_df)
    assert customers["repeat_customers_count"] == 1
    assert customers["one_time_customers_count"] == 1

    geo = get_geographical_analysis(clean_df)
    assert set(geo["Country"]) == {"United Kingdom", "France"}
    assert geo["Revenue"].sum() == pytest.approx(51.00)

    insights = generate_business_insights(clean_df, returns_df)
    assert len(insights["key_findings"]) >= 2

    filtered = filter_transactions(clean_df, countries=["France"])
    assert len(filtered) == 1
    assert len(filter_transactions(clean_df, search_text="regency")) == 1

    csv_bytes = export_dataframe_to_csv(filtered)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel
    assert b"France" in csv_bytes


def test_returns_analysis_respects_filters(sample_raw_df: pd.DataFrame) -> None:
    _, returns_df, cancelled_df, _ = clean_transactions(sample_raw_df)

    full = get_returns_analysis(returns_df, cancelled_df)
    assert full["total_returned_value"] == pytest.approx(5.10)
    assert full["distinct_cancelled_invoices"] == 1

    # The only return belongs to the UK; a France-only filter must show zero
    # cancellations even though the *unfiltered* cancelled_df is still passed.
    france_returns = filter_transactions(returns_df, countries=["France"])
    assert france_returns.empty
    france_analysis = get_returns_analysis(france_returns, cancelled_df)
    assert france_analysis["distinct_cancelled_invoices"] == 0
    assert france_analysis["total_returned_value"] == 0.0


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------
def test_sqlite_queries_match_python(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    clean_df, returns_df, _, _ = clean_transactions(sample_raw_df)
    rfm_df = score_and_segment_rfm(compute_rfm(clean_df))
    db_path = tmp_path / "test_ecom.db"

    counts = load_data_to_db(db_path, clean_df, returns_df, rfm_df)
    assert counts == {"transactions_loaded": 3, "returns_loaded": 1, "rfm_loaded": 2}
    assert get_table_counts(db_path) == {
        "transactions": 3,
        "returns_cancellations": 1,
        "rfm_segments": 2,
    }

    q1 = q01_total_revenue(db_path)
    assert float(q1.iloc[0]["total_revenue"]) == pytest.approx(51.00)
    assert int(q1.iloc[0]["total_orders"]) == 3
    assert int(q1.iloc[0]["unique_customers"]) == 2

    assert not q02_monthly_revenue(db_path).empty
    assert not q03_top_selling_products(db_path, limit=5).empty
    assert not q04_highest_revenue_products(db_path, limit=5).empty
    assert not q05_highest_spending_customers(db_path, limit=5).empty
    assert not q06_customer_purchase_frequency(db_path).empty
    assert not q07_country_wise_sales(db_path, limit=5).empty
    assert not q08_repeat_customer_analysis(db_path).empty
    assert not q09_returns_and_cancellations(db_path).empty
    assert not q10_product_revenue_contribution(db_path, limit=5).empty

    # The analytical query filter must agree with the Python filter.
    france = q01_total_revenue(db_path, country="France")
    assert float(france.iloc[0]["total_revenue"]) == pytest.approx(10.20)


def test_sqlite_guest_flag_is_zero_not_nan(tmp_path: Path, guest_raw_df: pd.DataFrame) -> None:
    clean_df, returns_df, _, _ = clean_transactions(guest_raw_df)
    db_path = tmp_path / "guests.db"
    load_data_to_db(db_path, clean_df, returns_df, None)

    guest_flags = run_query(
        db_path, "SELECT DISTINCT has_customer_id FROM transactions WHERE CustomerID = 'GUEST'"
    )
    assert guest_flags["has_customer_id"].tolist() == [0]

    rfm_names = run_query(db_path, "SELECT CustomerID FROM rfm_segments")
    assert rfm_names.empty  # no RFM written when rfm_df is None


def test_load_data_to_db_is_idempotent(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    clean_df, returns_df, _, _ = clean_transactions(sample_raw_df)
    db_path = tmp_path / "repeat.db"

    load_data_to_db(db_path, clean_df, returns_df)
    load_data_to_db(db_path, clean_df, returns_df)

    assert get_table_counts(db_path)["transactions"] == 3
    assert get_table_counts(db_path)["returns_cancellations"] == 1
