"""Download the original UCI workbook and build a regular daily SKU panel."""
from __future__ import annotations
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
ZIP_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
TRAIN_END = pd.Timestamp("2011-09-11")
VAL_START = TRAIN_END + pd.Timedelta(days=1)
TEST_START = pd.Timestamp("2011-10-24")
TEST_END = pd.Timestamp("2011-12-04")
START = pd.Timestamp("2010-12-01")

def download(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    z = root / "online_retail.zip"
    if not z.exists():
        tmp = z.with_suffix(".tmp")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(z)
    if hashlib.sha256(z.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("Unexpected source archive checksum")
    workbook = root / "Online Retail.xlsx"
    if not workbook.exists():
        with zipfile.ZipFile(z) as f:
            workbook.write_bytes(f.read("Online Retail.xlsx"))
    return workbook

def prepare(workbook: Path, output: Path, top_n: int = 6) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_excel(workbook, dtype={"InvoiceNo":str,"StockCode":str},
                        usecols=["InvoiceNo","StockCode","Description","Quantity","InvoiceDate","UnitPrice","Country"])
    raw_count = len(raw)
    # Keep observed UK purchases of ordinary merchandise; exclude returns, fees, invalid records.
    mask = (raw.Country.eq("United Kingdom") & raw.Quantity.gt(0) & raw.UnitPrice.gt(0)
            & ~raw.InvoiceNo.str.upper().str.startswith("C", na=False)
            & raw.StockCode.str.fullmatch(r"[0-9]{5}[A-Z]?", na=False))
    sales = raw.loc[mask].copy()
    sales["date"] = pd.to_datetime(sales.InvoiceDate).dt.normalize()
    sales = sales[sales.date.between(START,TEST_END)].copy()
    train = sales[sales.date <= TRAIN_END].copy()
    ranks = train.groupby("StockCode").agg(invoice_lines=("InvoiceNo","size"),
             first_sale=("date","min"), active_days=("date","nunique"))
    ranks = ranks[(ranks.first_sale == START) & (ranks.active_days >= 120)]
    skus = ranks.sort_values(["invoice_lines"],ascending=False,kind="stable").head(top_n).index.tolist()
    if len(skus)!=top_n:
        raise ValueError("Insufficient eligible products in training window")
    names = (train[train.StockCode.isin(skus)].groupby("StockCode").Description
             .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else "Unnamed product").to_dict())
    selected = sales[sales.StockCode.isin(skus)].copy()
    selected["revenue"] = selected.Quantity*selected.UnitPrice
    daily = selected.groupby(["StockCode","date"],as_index=False).agg(units=("Quantity","sum"),revenue=("revenue","sum"))
    idx = pd.MultiIndex.from_product([skus,pd.date_range(START,TEST_END,freq="D")],names=["StockCode","date"])
    panel = daily.set_index(["StockCode","date"]).reindex(idx).reset_index()
    panel["observed_price"] = panel.revenue/panel.units
    # Forward fill only after observation; no backfill and no use of future actual price in forecasts.
    panel["last_price"] = panel.groupby("StockCode",sort=False).observed_price.ffill()
    if panel.last_price.isna().any():
        raise ValueError("Product must have a first-day price")
    panel["units"] = panel.units.fillna(0).astype(int)
    panel["revenue"] = panel.revenue.fillna(0)
    panel["product"] = panel.StockCode.map(names)
    panel = panel.rename(columns={"StockCode":"sku"}).sort_values(["sku","date"]).reset_index(drop=True)
    panel["split"] = "train"
    panel.loc[panel.date>=VAL_START,"split"]="validation"
    panel.loc[panel.date>=TEST_START,"split"]="test"
    stats = {"source":"UCI Online Retail, Chen (2015), DOI: 10.24432/C5BW33, CC BY 4.0",
             "source_archive_sha256":ZIP_SHA256,"raw_rows":raw_count,"eligible_uk_purchase_lines":len(sales),
             "selected_purchase_lines":len(selected),"skus":skus,"products":names,
             "panel_rows":len(panel),"start":str(START.date()),"train_end":str(TRAIN_END.date()),
             "validation_start":str(VAL_START.date()),"test_start":str(TEST_START.date()),"test_end":str(TEST_END.date()),
             "split_rows":panel.split.value_counts().to_dict(),
             "selection":"Top invoice-line frequency on training data only; regular merchandise, first-day sale, >=120 active training days",
             "sales_proxy":"Zero recorded purchases on a date become zero observed sales; latent demand and stock availability are unknown.",
             "raw_data_excluded":"No customer or invoice IDs are stored in derived daily panel."}
    output.mkdir(parents=True,exist_ok=True)
    panel.to_csv(output/"daily_panel.csv",index=False,float_format="%.6f")
    (output/"data_summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    return panel, stats

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path("data/raw"))
    p.add_argument("--output",type=Path,default=Path("data/processed"))
    a=p.parse_args()
    _,stats=prepare(download(a.raw),a.output)
    print(json.dumps(stats,indent=2))
