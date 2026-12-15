"""Download UCI Online Retail and prepare real month-country aggregates."""
from pathlib import Path
import urllib.request
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
xlsx = DATA / "Online Retail.xlsx"
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
if not xlsx.exists():
    print("Downloading official UCI Online Retail workbook...")
    urllib.request.urlretrieve(url, xlsx)

df = pd.read_excel(xlsx, engine="openpyxl")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
df = df[df["InvoiceDate"].notna() & df["Quantity"].gt(0) & df["UnitPrice"].gt(0)
        & ~df["InvoiceNo"].astype(str).str.startswith("C", na=False)].copy()
df["Revenue"] = df["Quantity"] * df["UnitPrice"]
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)
summary = (df.groupby(["Month", "Country"], as_index=False)
    .agg(Revenue=("Revenue", "sum"), Units_Sold=("Quantity", "sum"),
         Unique_Invoices=("InvoiceNo", "nunique"), Unique_Products=("StockCode", "nunique")))
summary.to_csv(DATA / "numeric_sample.csv", index=False)
print(f"Prepared {len(summary):,} month-country rows from {len(df):,} valid sales lines.")
print("Saved data/numeric_sample.csv. Revenue is not profit; no cost field exists.")
