"""openFDA client with retry and date windowing. Notes on the API limits:
- No API key: limit must be <= 999 (1000 returns 403 API_KEY_MISSING); 240 req/min and 1,000 req/day per IP.
- A 403 with API_KEY_MISSING is also what the rate limiter returns; back off and retry.
- skip must stay below 25,000: split big searches by date windows (see windows()).
- Hyphenated IDs (recall numbers) break unquoted OR lists; pull enforcement by year and join locally.
- The report-level manufacturer_name field is blank in current MAUDE; use device[].manufacturer_d_name.
- HTTP 500 is returned by `sort` on k_number:DEN* searches and by `count=decision_code` on
  510k; get() retries 500s for ~12 min, so avoid those calls. Original PMAs have supplement_number == "" (not missing).
  HDEs (H numbers) are not in device/pma; De Novos (DEN) are in device/510k.
Set OPENFDA_API_KEY in the environment (key registered at open.fda.gov), or place the key in KEY_FILE
(~/.config/openfda/key.txt), to lift the limits; the key is read at call time and never printed.
- A single day can exceed the skip cap (device/udi 2015-10-24 holds 31,581 records): windows(days=True) splits months
  into days and flags any day still above the cap so the caller can split it further.
"""
import os, time, pathlib, requests
BASE = "https://api.fda.gov/device/{}.json"
KEY_FILE = pathlib.Path.home() / ".config/openfda/key.txt"
_S = requests.Session()

def api_key():
    k = os.environ.get("OPENFDA_API_KEY", "").strip()
    if not k and KEY_FILE.exists(): k = KEY_FILE.read_text().strip()
    return k or None

def get(endpoint, params, tries=8, pause=20):
    params = dict(params)
    if api_key(): params["api_key"] = api_key()
    for k in range(tries):
        r = _S.get(BASE.format(endpoint), params=params, timeout=180)
        if r.status_code == 404: return {"results": [], "meta": {"results": {"total": 0}}}
        if r.status_code in (403, 429) or r.status_code >= 500:
            time.sleep(pause * (k + 1)); continue
        r.raise_for_status(); return r.json()
    raise RuntimeError(f"openFDA failed: {endpoint} {params}")

def total(endpoint, search):
    return get(endpoint, {"search": search, "limit": 1}).get("meta", {}).get("results", {}).get("total", 0)

def windows(endpoint, search, date_field, days=False):
    """Split a search into per-year (or per-month when a year exceeds 24,000) windows under the skip cap.
    days=True returns (search, n, over_cap) triples and splits months above 24,000 into single days."""
    d = get(endpoint, {"search": search, "count": date_field})
    per = {}
    for r in d.get("results", []):
        y, ym, ymd = r["time"][:4], r["time"][:6], r["time"][:8]
        per.setdefault(y, {}).setdefault(ym, {}).setdefault(ymd, 0); per[y][ym][ymd] += r["count"]
    out = []
    for y, months in sorted(per.items()):
        n = sum(sum(m.values()) for m in months.values())
        if n <= 24000: out.append((f"{search} AND {date_field}:[{y}0101 TO {y}1231]", n)); continue
        for ym, dd in sorted(months.items()):
            c = sum(dd.values())
            if c <= 24000 or not days: out.append((f"{search} AND {date_field}:[{ym}01 TO {ym}31]", c)); continue
            out += [(f"{search} AND {date_field}:[{ymd} TO {ymd}]", k) for ymd, k in sorted(dd.items())]
    return [(s, n, n > 24000) for s, n in out] if days else out

def pull(endpoint, search, date_field=None, page=999, sleep=0.4):
    """Yield every record for a search, windowing by date when needed."""
    n = total(endpoint, search)
    wins = [(search, n)] if n <= 24000 or not date_field else windows(endpoint, search, date_field)
    for s, m in wins:
        for skip in range(0, m, page):
            for rec in get(endpoint, {"search": s, "limit": page, "skip": skip}).get("results", []):
                yield rec
            time.sleep(sleep)
