"""Interactive Streamlit E-Commerce Sales & Revenue Analytics dashboard.

Run with::

    streamlit run app.py

The dashboard accepts a user-uploaded ``.csv`` / ``.xlsx`` / ``.xls`` file
(Online Retail schema, with common column-name aliases), validates and cleans
it, builds an RFM segmentation, caches the result in SQLite, and renders the
seven analytical views plus a data-quality audit.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
import pandas as pd
import plotly.express as px
import streamlit as st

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
from src.config import (
    ACCENT_COLOR,
    DB_PATH,
    MAX_UPLOAD_MB,
    PRIMARY_COLOR,
    PROCESSED_DIR,
    RAW_DIR,
    SAMPLE_DIR,
    ensure_directories,
)
from src.customer_segmentation import (
    SEGMENT_COLORS,
    compute_rfm,
    get_segment_recommendations,
    get_segment_summary,
    score_and_segment_rfm,
)
from src.data_processing import (
    DatasetValidationError,
    REQUIRED_COLUMNS,
    build_data_quality_report,
    clean_transactions,
    export_dataframe_to_csv,
    load_raw_dataset,
    persist_uploaded_file,
    save_processed_data,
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
)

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
