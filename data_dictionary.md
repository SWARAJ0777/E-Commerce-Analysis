# Data Dictionary

## Source file columns

| Column | Pandas dtype after cleaning | Description | Rules |
|---|---|---|---|
| `InvoiceNo` | string | Invoice / order identifier | `C` prefix = cancellation; `.0` suffixes stripped |
| `StockCode` | string (upper) | Product / SKU code | Uppercased and trimmed |
| `Description` | string | Product name | Blank → `Unknown Product` |
| `Quantity` | float64 (raw), int-like | Units on the line | Negative = return; 0 excluded from completed sales |
| `InvoiceDate` | datetime64[ns] | Transaction timestamp | Unparseable rows dropped |
| `UnitPrice` | float64 | Price per unit | ≤ 0 excluded from completed sales |
| `CustomerID` | string | Customer identifier | Missing → `GUEST`; `has_customer_id = False` |
| `Country` | string | Customer country | Blank → `Unspecified` |

## Derived columns (cleaning output)

| Column | Type | Description |
|---|---|---|
| `LineTotal` | float | `Quantity × UnitPrice` |
| `has_customer_id` | bool | `False` for guest / anonymous rows |
| `is_cancelled_invoice` | bool | `InvoiceNo` starts with `C` |
| `is_return_transaction` | bool | Cancelled invoice **or** negative quantity |
| `is_non_merchandise` | bool | Stock code in `POST`, `D`, `M`, `BANK CHARGES`, `PADS`, `DOT`, `CRUK`, `S`, `B` |
| `is_high_value_outlier` | bool | `LineTotal > Q3 + 3 × IQR` (informational only) |
| `InvoiceDateOnly` | date | Calendar date |
| `YearMonth` | string | `YYYY-MM` period |
| `Year` | int | Calendar year |
| `ReturnAmount` | float | `abs(LineTotal)` for negative return lines, else `0` |

## DataFrames returned by `clean_transactions()`

| Object | Rows | Purpose |
|---|---|---|
| `clean_df` | Completed sales only | KPIs, trends, products, customers, geography |
| `returns_df` | All returns + cancellations | Returns tab and net revenue |
| `cancelled_df` | Cancelled invoices only | Cancellation counts |
| `summary_report` | dict | Cleaning audit and revenue reconciliation |

## RFM output

| Column | Description |
|---|---|
| `Recency` | Days since the customer's last purchase (from max date + 1) |
| `Frequency` | Distinct invoices |
| `Monetary` | Total spend |
| `AvgOrderValue` | `Monetary / Frequency` |
| `R_Score`, `F_Score`, `M_Score` | 1–5 quintile scores (Recency reversed) |
| `RFM_Score` | Concatenated three-digit score, e.g. `555` |
| `Segment` | Champions · Loyal Customers · Potential Loyalists · New Customers · At-Risk Customers · Hibernating Customers |

## SQLite tables

### `transactions`
`id`, `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate` (ISO text),
`UnitPrice`, `CustomerID`, `has_customer_id` (0/1), `Country`, `LineTotal`,
`YearMonth`, `Year`.

### `returns_cancellations`
`id`, `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`,
`UnitPrice`, `CustomerID`, `Country`, `LineTotal`, `ReturnAmount`,
`is_cancelled_invoice` (0/1).

### `rfm_segments`
`CustomerID` (PK), `Recency`, `Frequency`, `Monetary`, `R_Score`, `F_Score`,
`M_Score`, `RFM_Score`, `Segment`.

## Revenue formulas

```text
Gross Revenue  = SUM(LineTotal) for completed sales
Returned Value = SUM(ABS(LineTotal)) for return/cancellation lines with LineTotal < 0
Net Revenue    = Gross Revenue − Returned Value
AOV            = Gross Revenue / COUNT(DISTINCT InvoiceNo)
Return Rate    = Returned Value / Gross Revenue × 100
```
