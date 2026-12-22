"""Phase 1: slim CSV of every 510(k) in the openFDA bulk file (read from the zip; raw file untouched).

Input: data/raw/openfda/device-510k-0001-of-0001_20260923.json.zip, the openFDA 510(k) bulk download
(https://download.open.fda.gov/device/510k/device-510k-0001-of-0001.json.zip). Output: data/derived/k510_reference_20260923.csv.
"""
import json, zipfile
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
z = zipfile.ZipFile(ROOT / "data/raw/openfda/device-510k-0001-of-0001_20260923.json.zip")
recs = json.load(z.open(z.namelist()[0]))["results"]
keep = ["k_number", "applicant", "decision_date", "date_received", "product_code", "device_name", "clearance_type", "decision_code"]
df = pd.DataFrame([{k: r.get(k) for k in keep} for r in recs])
df.to_csv(ROOT / "data/derived/k510_reference_20260923.csv", index=False)
print(len(df), df.k_number.str[:1].value_counts().to_dict(), df.decision_date.min(), df.decision_date.max())
