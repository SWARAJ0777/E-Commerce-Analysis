"""SQLite database management and parameterised analytical queries.

The SQLite file is a *derived artefact* (a query cache), never the source of
truth: it is rebuilt from the cleaned DataFrame on every pipeline run.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable, Iterator, Union

import pandas as pd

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
