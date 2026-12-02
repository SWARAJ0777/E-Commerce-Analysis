"""Exploratory data analysis (EDA), KPI calculations, trends and insights.

All functions are pure: they accept a DataFrame and return a DataFrame/dict,
which keeps them easy to unit-test and reuse from notebooks or the CLI.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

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
