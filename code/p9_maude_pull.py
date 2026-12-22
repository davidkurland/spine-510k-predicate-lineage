"""Phase 9: pull MAUDE reports for the cohort's spine product codes from openFDA device/event (2014-01-01 to 2026-09-30),
keeping only the fields needed for monthly complaint features: report number, date_received, date_of_event, event_type,
pma_pmn_number, product_problems, product code, manufacturer name, report source, remedial/retrospective hints
(type_of_report, date_manufacturer_received). Written as a raw field-subset pull (never edited afterwards):
data/raw/openfda/maude_spine_fields_20260930.jsonl"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from spineintel import openfda
OUT = ROOT / "data/raw/openfda/maude_spine_fields_20260930.jsonl"
assert not OUT.exists(), f"{OUT.name} already exists; rename it before downloading again"
codes = "(KWP KWQ MAX MNH MNI MQP MRW NKB NQP NQW ODP OQB OSH OVD OVE PHM PLR HAW OLO)"
n = 0
with open(OUT, "w") as fh:
    for y in range(2014, 2027):
        s = f"device.device_report_product_code:{codes} AND date_received:[{y}0101 TO {y}1231]"
        for r in openfda.pull("event", s, date_field="date_received"):
            dv = (r.get("device") or [{}])[0]
            fh.write(json.dumps({"mdr_report_key": r.get("mdr_report_key"), "report_number": r.get("report_number"),
                                 "date_received": r.get("date_received"), "date_of_event": r.get("date_of_event"),
                                 "date_manufacturer_received": r.get("date_manufacturer_received"), "event_type": r.get("event_type"),
                                 "pma_pmn_number": r.get("pma_pmn_number"), "product_problems": r.get("product_problems"),
                                 "type_of_report": r.get("type_of_report"), "report_source_code": r.get("report_source_code"),
                                 "product_code": dv.get("device_report_product_code"), "manufacturer": dv.get("manufacturer_d_name"),
                                 "brand": dv.get("brand_name")}) + "\n")
            n += 1
        print(y, n, flush=True)
print("done", n)
