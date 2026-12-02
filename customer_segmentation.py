"""RFM customer scoring and behavioural segmentation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
