"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Small, deliberately messy Online Retail extract.

    Contains an exact duplicate, a repeat customer, a one-time customer, a
    cancelled invoice and a zero-price line.
    """
    return pd.DataFrame(
        [
            {
                "InvoiceNo": "536365",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "Quantity": 6,
                "InvoiceDate": "2024-01-10 09:00:00",
                "UnitPrice": 2.55,
                "CustomerID": 17850.0,
                "Country": "United Kingdom",
            },
            {
                "InvoiceNo": "536365",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "Quantity": 6,
                "InvoiceDate": "2024-01-10 09:00:00",
                "UnitPrice": 2.55,
                "CustomerID": 17850.0,
                "Country": "United Kingdom",
            },
            {
                "InvoiceNo": "536400",
                "StockCode": "22423",
                "Description": "REGENCY CAKESTAND 3 TIER",
                "Quantity": 2,
                "InvoiceDate": "2024-02-14 11:30:00",
                "UnitPrice": 12.75,
                "CustomerID": 17850.0,
                "Country": "United Kingdom",
            },
            {
                "InvoiceNo": "536410",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "Quantity": 4,
                "InvoiceDate": "2024-02-18 14:15:00",
                "UnitPrice": 2.55,
                "CustomerID": 12583.0,
                "Country": "France",
            },
            {
                "InvoiceNo": "C536500",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "Quantity": -2,
                "InvoiceDate": "2024-02-20 10:00:00",
                "UnitPrice": 2.55,
                "CustomerID": 17850.0,
                "Country": "United Kingdom",
            },
            {
                "InvoiceNo": "536510",
                "StockCode": "99999",
                "Description": "BAD PRICE ITEM",
                "Quantity": 1,
                "InvoiceDate": "2024-02-21 10:00:00",
                "UnitPrice": 0.0,
                "CustomerID": 12583.0,
                "Country": "France",
            },
        ]
    )


@pytest.fixture
def guest_raw_df() -> pd.DataFrame:
    """Two guests plus one identified customer."""
    return pd.DataFrame(
        [
            {
                "InvoiceNo": "700001",
                "StockCode": "A1",
                "Description": "GUEST ITEM",
                "Quantity": 2,
                "InvoiceDate": "2024-03-01 10:00:00",
                "UnitPrice": 10.0,
                "CustomerID": None,
                "Country": "Germany",
            },
            {
                "InvoiceNo": "700002",
                "StockCode": "A2",
                "Description": "GUEST ITEM TWO",
                "Quantity": 1,
                "InvoiceDate": "2024-03-02 10:00:00",
                "UnitPrice": 5.0,
                "CustomerID": "",
                "Country": "Germany",
            },
            {
                "InvoiceNo": "700003",
                "StockCode": "A3",
                "Description": "KNOWN ITEM",
                "Quantity": 1,
                "InvoiceDate": "2024-03-03 10:00:00",
                "UnitPrice": 20.0,
                "CustomerID": 9001,
                "Country": "Germany",
            },
        ]
    )
