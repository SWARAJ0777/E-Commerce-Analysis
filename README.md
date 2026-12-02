# E-Commerce Sales & Revenue Analytics

An end-to-end analytics project for transactional e-commerce data: a **Streamlit
dashboard** where an end user uploads a CSV/Excel file and immediately gets KPIs,
sales trends, product performance, customer/RFM segmentation, geography, returns
and written business insights — backed by **Pandas**, **SQLite**, and **Plotly**.

Built around the **UCI Online Retail** dataset schema, but the loader accepts
files from other systems by mapping common column aliases automatically.

---

## Highlights

- **User file upload** (`.csv`, `.xlsx`, `.xls`) with size limits, friendly
  validation errors, encoding/delimiter detection, and an optional timestamped
  copy saved to `data/raw/`.
- **Zero-setup demo**: a bundled 8,000-row sample opens automatically, so the
  dashboard renders on first launch.
- **8 dashboard tabs**: Executive Overview · Sales · Products · Customers (RFM) ·
  Geography · Returns · Business Insights · Dataset & Data Quality.
- **Correct revenue accounting**: cancellations and returns are separated so
  they are never double-counted. Net revenue = gross − returned value.
- **RFM segmentation** with 1–5 scoring that is safe on tiny or skewed samples.
- **10 parameterised SQL queries** in SQLite, shown live in the UI.
- **Automated tests**: 19 pytest tests, including a headless render test that
  executes the entire Streamlit app.
- **CLI batch pipeline** for reproducible outputs without the UI.

---

## Quick start

### Windows (PowerShell)

```powershell
cd "C:\Users\Swaraj tawade\OneDrive\Desktop\ecommerce-sales-analytics"

# One-time setup
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py
```

### macOS / Linux

```bash
cd ecommerce-sales-analytics
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>. On first launch it loads
`data/sample/sample_online_retail.csv`; use the sidebar to upload your own file
or select the full dataset from `data/raw/`.

> Tested with Python 3.14, pandas 2.3, NumPy 2.5, Streamlit 1.68, Plotly 6.9.
> Python 3.10+ is supported.

---

## Uploading your own file

1. Open the sidebar → **Upload your sales file**.
2. Drop in a `.csv`, `.xlsx`, or `.xls` file (max **200 MB**).
3. The app validates, cleans, segments and indexes the data, then renders every
   tab for that dataset.

**Required columns** (one row per invoice line):

| Column | Meaning |
|---|---|
| `InvoiceNo` | Invoice / order id (`C...` = cancellation) |
| `StockCode` | Product / SKU code |
| `Description` | Product name |
| `Quantity` | Units (negative = return) |
| `InvoiceDate` | Date or datetime of the line |
| `UnitPrice` | Price per unit |
| `CustomerID` | Customer id (blank = guest) |
| `Country` | Customer country |

**Common aliases are mapped automatically**, so exports from Shopify, WooCommerce,
or internal warehouses usually load without renaming:

| Accepted aliases (case/punctuation-insensitive) | Canonical |
|---|---|
| `Invoice`, `Invoice Number`, `Order ID`, `Order No`, `Transaction ID` | `InvoiceNo` |
| `SKU`, `Product Code`, `Item Code` | `StockCode` |
| `Product`, `Product Name`, `Item`, `Item Description` | `Description` |
| `Qty`, `Units`, `Units Sold` | `Quantity` |
| `Order Date`, `Date`, `Transaction Date` | `InvoiceDate` |
| `Price`, `Item Price`, `Sale Price` | `UnitPrice` |
| `Customer`, `Customer No`, `Customer Key` | `CustomerID` |
| `Region`, `Market` | `Country` |

**CSV handling:** UTF-8, UTF-8-BOM, CP1252 and Latin-1 are tried in order, and
comma / semicolon / tab delimiters are detected automatically.

**Guest rows are kept** (they still generate revenue) but are excluded from
customer-level RFM analysis. Missing IDs become `GUEST`.

Download a ready-to-fill CSV template from **Dataset & Data Quality → Download
CSV Template**.

---

## Project structure

```text
ecommerce-sales-analytics/
├── app.py                        # Streamlit entry point (UI + upload workflow)
├── run_pipeline.py               # CLI: clean → segment → persist → SQLite
├── requirements.txt              # Runtime + test dependencies
├── pyproject.toml                # Package metadata and pytest config
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml               # Theme + 200 MB upload limit
├── data/
│   ├── raw/                      # Full dataset(s); git-ignored
│   │   └── Online Retail.xlsx
│   ├── processed/                # Cleaned CSVs written by the pipeline
│   └── sample/
│       └── sample_online_retail.csv
├── reports/
│   ├── ecommerce_analytics.db    # SQLite cache (rebuilt per dataset)
│   └── pipeline_summary.json     # Latest CLI run summary
├── scripts/
│   └── make_sample_data.py       # Build the small demo dataset
├── src/
│   ├── __init__.py
│   ├── config.py                 # Central paths and settings
│   ├── data_processing.py        # Load / validate / clean / export
│   ├── analysis.py               # KPIs, trends, products, customers, geography
│   ├── customer_segmentation.py  # RFM scoring and segments
│   └── database.py               # SQLite schema + 10 analytical queries
├── tests/
│   ├── __init__.py
│   ├── conftest.py               # Shared fixtures and sys.path setup
│   ├── test_project.py           # Unit + integration tests
│   └── test_app_smoke.py         # Headless full-app render test
└── docs/
    └── data_dictionary.md        # Field and table definitions
```

Generated folders (`data/processed/`, `reports/`) are recreated automatically
and are not committed.

---

## How the pipeline works

```text
Upload / local file / CLI
        │
        ▼
load_raw_dataset()        → validate extension, encoding, required columns
        │
        ▼
clean_transactions()      → de-duplicate, parse dates/numbers, split returns,
        │                   flag guests & outliers, compute gross/returned/net
        ├──────────────► save_processed_data()  → data/processed/*.csv
        ▼
compute_rfm() + score_and_segment_rfm()        → customer segments
        │
        ▼
load_data_to_db()         → reports/ecommerce_analytics.db (bulk insert)
        │
        ▼
Streamlit tabs            → KPIs, charts, tables, CSV downloads, SQL explorer
```

### Cleaning rules

- Exact duplicate rows removed.
- Unparseable dates and non-numeric quantity/price rows removed (counted).
- Returns = negative quantity **or** invoice starting with `C`; kept separately.
- Completed sales = positive quantity, strictly positive price, not cancelled.
- High-value lines are **flagged** (`is_high_value_outlier`), never dropped.
- Missing `Description` → `Unknown Product`; missing `Country` → `Unspecified`.

### Revenue definitions

| Metric | Definition |
|---|---|
| Gross Revenue | `sum(Quantity × UnitPrice)` over completed sales |
| Returned Value | `sum(abs(LineTotal))` over negative return/cancellation lines |
| Net Revenue | Gross Revenue − Returned Value |

A `C` invoice with a *positive* quantity is treated as a return row but never
reduces revenue (it would otherwise create fake "negative returns").

---

## SQLite layer

The database is a **derived cache**, cleared and rebuilt on each dataset load.
Tables: `transactions`, `returns_cancellations`, `rfm_segments` (indexed on
invoice, customer, country, date, stock code).

The UI exposes ten parameterised queries:

1. Total revenue & KPIs
2. Monthly revenue
3. Top-selling products (units)
4. Highest-revenue products
5. Highest-spending customers
6. Customer purchase-frequency distribution
7. Country-wise sales
8. Repeat vs. one-time customers
9. Returns & cancellations
10. Product revenue contribution (%)

Every query uses `?` placeholders — no SQL string interpolation of user input.

---

## CLI usage

```bash
# Process the default file in data/raw/
python run_pipeline.py

# Explicit file, skip the SQLite cache
python run_pipeline.py "data/raw/Online Retail.xlsx" --no-db

# Rebuild the bundled demo sample (8,000 rows)
python scripts/make_sample_data.py --rows 8000
```

Outputs: `data/processed/*.csv`, `reports/ecommerce_analytics.db`, and
`reports/pipeline_summary.json`.

---

## Testing

```bash
python -m pytest              # all tests
python -m pytest -v           # verbose
python -m pytest tests/test_app_smoke.py   # render the whole app headlessly
```

Coverage includes: path/Excel/upload loading, alias + CP1252 + semicolon CSVs,
validation failures, cleaning and revenue reconciliation, guest handling,
positive-quantity cancellations, RFM edge cases, all trend granularities,
returns filtering, every SQL query, DB idempotency, and a full app render.

---

## Dataset

The full dataset is the **UCI Machine Learning Repository – Online Retail**
(541,909 rows, Dec 2010 – Dec 2011). Place `Online Retail.xlsx` in `data/raw/`.
The bundled sample is a random 8,000-row extract, committed so the dashboard
works out of the box.

Reference: Daqing Chen, Sai Liang Sain, and Kun Guo, *Data Mining for the Online
Retail Industry*, UCI ML Repository.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: src` | Run commands from the project root; `pyproject.toml` sets `pythonpath = ["."]`. |
| `streamlit: command not found` | Activate the venv, or run `python -m streamlit run app.py`. |
| Upload is rejected | Check the required columns; download the template from the Data Quality tab. |
| Old data still showing | Sidebar → **Clear cache & reload**. |
| Port already in use | `streamlit run app.py --server.port 8502`. |
| Excel load is slow | Use the CSV sample, or convert the 22 MB workbook to CSV first. |

---

## Possible next steps

- Category-level analysis by mapping `StockCode` prefixes.
- Cohort retention heatmap and CLV modelling.
- Forecasting (Prophet/ARIMA) on monthly revenue.
- Deploy to Streamlit Community Cloud with a `requirements.txt` lock.
