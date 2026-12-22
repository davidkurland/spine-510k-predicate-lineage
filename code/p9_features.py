"""Phase 9: feature store for recall prediction, one row per device-year interval of data/derived/p6_panel.csv.

Every time-varying feature uses only information dated before the interval start s, with a 90-day publication lag
for recall events (FDA posts recalls weeks to months after initiation) and complete prior calendar years for MAUDE.

Blocks (column prefixes):
  base_   age since clearance, calendar year, log window (class and company indicators are added by the modelling scripts)
  lin_    static lineage and submission terms from the Phase 5-6 models
  rev_    review process: log review days, third-party review, clearance type, decision year pace of the sponsor
  des_    design and testing: material and design flags from the summary text and GUDID brand research, standards cited
  fam_    family recalls in the 12 months before s (lagged): direct predicates, generation 2, siblings (clearances
          sharing a direct predicate), descendants (clearances citing this device), lineage family, 36-month family count
  mkt_    recalls in the same product code (any company) and the same parent + class in the 12 months before s
  co_     sponsor recall history across ALL FDA device recalls (recalling firm matched to the sponsor), 12 and 36 months
  evo_    the device's own evolution before s: later clearances citing it (all, same company in the past 12 months),
          years since its last same-company modification
  mde_    MAUDE reports on this K number in the prior calendar year and cumulatively since 2015 (implant product
          codes; retrospective batches removed), and the device's brand family and sponsor volumes; NaN before 2016
Output: data/derived/p9_features.csv, and p9_feature_dictionary.csv (feature-to-block map for the blocks above)
"""
import re
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
from spineintel import companies

H = (Path(__file__).resolve().parents[1] / "data/external")
LAG = pd.Timedelta(days=90)

P = pd.read_csv(ROOT / "data/derived/p6_panel.csv", parse_dates=["start"])
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv", parse_dates=["s_date"])
nodes = pd.read_csv(ROOT / "data/derived/graph_nodes.csv", parse_dates=["decision_date"]).set_index("number")
ref = pd.read_csv(ROOT / "data/derived/k510_reference_20260923.csv", dtype=str).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
kc = pd.read_csv(H / "device_intelligence/k510_classified_20260925_v2.csv", parse_dates=["decision_date", "date_received"]).drop_duplicates("k_number").set_index("k_number")
attr = pd.read_csv(H / "udi_portfolio/k_attr_flags_20260925_v2.csv").drop_duplicates("k_number").set_index("k_number")
mk = pd.read_csv(H / "device_intelligence/maude_k_year_counts_20260925.csv")
mf = pd.read_csv(H / "device_intelligence/maude_family_year_counts_20260925.csv")

K = P.k_number.unique()
dec = f.decision_date.reindex(K)
X = P[["k_number", "age", "start", "calyear", "window", "y_any", "y_nonjoint", "y_design", "y_label", "cls", "company", "family"]].copy()

# ---------------- base ----------------
X["base_age"] = X.age
X["base_cal"] = X.calyear
X["base_log_window"] = np.log(X.window.clip(lower=1 / 365))

# ---------------- lin (static, as in Phase 5-6) ----------------
for c in ["n_pred", "pred_age_newest", "cross_strict", "split_proxy", "root_pma", "clinical_any", "additive_any", "porous_any",
          "special", "rec_before_design", "rec_before_other", "log_pred_indeg", "log_n_di", "no_gudid", "log_co_recall",
          "pred_recalled_since"]:
    X["lin_" + c] = P[c].astype(float)
X["lin_log_n_pred"] = np.log1p(X.pop("lin_n_pred"))
X["lin_log_firm_exp"] = np.log1p(P.firm_experience)
for c in ["gen_long", "n_ancestors", "n_anc_recalled_before", "pred_age_oldest", "n_pred_codes", "other_code", "depth_censored"]:
    X["lin_" + c] = X.k_number.map(f[c]).astype(float)
X["lin_log_n_ancestors"] = np.log1p(X.pop("lin_n_ancestors"))
X["lin_anc_recalled_share"] = X.pop("lin_n_anc_recalled_before") / np.exp(X.lin_log_n_ancestors).clip(lower=1)

# ---------------- rev ----------------
rd = (kc.decision_date - kc.date_received).dt.days
X["rev_log_review_days"] = np.log1p(X.k_number.map(rd).astype(float))
X["rev_third_party"] = X.k_number.map(kc.third_party.eq("Y")).astype(float)
X["rev_abbreviated"] = X.k_number.map(kc.clearance_type.eq("Abbreviated")).astype(float)
# sponsor pace: same-parent spine clearances in the 12 months before this clearance
kk = kc[["parent", "decision_date"]].dropna().sort_values("decision_date")
by_par_dec = {p: g.decision_date.values for p, g in kk.groupby("parent")}
def pace(k):
    p, d = kc.parent.get(k), kc.decision_date.get(k)
    if pd.isna(d) or p is None or p == "Other": return np.nan
    a = by_par_dec[p]; return bisect_left(a, np.datetime64(d)) - bisect_left(a, np.datetime64(d - pd.DateOffset(years=1)))
X["rev_log_sponsor_pace"] = np.log1p(X.k_number.map({k: pace(k) for k in K}).astype(float))

# ---------------- des ----------------
for c in ["n_astm", "mat_peek", "mat_titanium", "mat_cocr", "mat_stainless", "mat_additive", "mat_porous",
          "mat_ha_coating", "mat_expandable", "mat_patient_specific", "mat_navigation"]:
    X["des_" + c] = X.k_number.map(f[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}) if f[c].dtype == object else f[c]).astype(float)
std = X.k_number.map(f.astm).fillna("")
for s_ in ["F2077", "F1717", "F2267", "F2026", "F1798", "F1537", "F3001", "F543", "F1877", "F2193", "F1472", "F2052"]:
    X["des_std_" + s_.lower()] = std.str.contains(s_, regex=False).astype(float)
X["des_n_iso"] = X.k_number.map(f.iso).fillna("").str.count(r"\d{4,5}").astype(float)
X["des_perf_unclear"] = X.k_number.map(f.performance).ne("bench").astype(float)
X["des_clin_stated"] = X.k_number.map(f.clinical_data).isin(["some", "mixed"]).astype(float)
for c in [c for c in kc.columns if c.startswith("th_")]:
    X["des_" + re.sub(r"\W+", "_", c.lower())] = X.k_number.map(kc[c]).astype(float)
for c in ["additive", "porous", "expandable", "integrated_fixation", "patient_specific"]:
    X["des_udi_" + c] = X.k_number.map(attr[c].map({True: 1.0, False: 0.0, "true": 1.0, "false": 0.0})).astype(float)
X["des_udi_log_n_dis"] = np.log1p(X.k_number.map(attr.n_dis).astype(float))
name = X.k_number.map(ref.device_name).fillna("").str.upper()
for w in ["CAGE", "SCREW", "PLATE", "ROD", "HOOK", "CERVICAL", "LUMBAR", "EXPANDABLE", "PEEK", "TITANIUM", "MIS", "PERCUTANEOUS",
          "NAVIGAT", "ROBOT", "SPACER", "CORPECTOMY", "SACROILIAC", "OCCIP", "INTERBODY", "SYSTEM"]:
    X["des_name_" + w.lower()] = name.str.contains(w, regex=False).astype(float)

# ---------------- recall events (all FDA devices) ----------------
rec["design"] = rec.root_cause.fillna("").str.contains("design", case=False) & ~rec.root_cause.fillna("").str.contains("label", case=False)
ev = rec.groupby(["k_number", "res_event_number"]).agg(t=("event_date_initiated", "min"), firm=("recalling_firm", "first"),
                                                        code=("product_code", "first"), design=("design", "any")).reset_index()
ev_k = {k: g for k, g in ev.groupby("k_number")}

def merged(ks):
    """sorted unique event dates (one per event number) across a set of K numbers"""
    gs = [ev_k[k] for k in ks if k in ev_k]
    if not gs: return np.array([], dtype="datetime64[ns]"), np.array([], dtype="datetime64[ns]")
    g = pd.concat(gs).sort_values("t").drop_duplicates("res_event_number")
    return np.sort(g.t.values), np.sort(g[g.design].t.values)

def count(arr, s, months):
    hi = np.datetime64(s - LAG); lo = np.datetime64(s - LAG - pd.DateOffset(months=months))
    return bisect_right(arr, hi) - bisect_right(arr, lo)

preds1 = E.groupby("subject").number.apply(set).to_dict()
cites = E.groupby("number").subject.apply(set).to_dict()
anc2 = {k: set().union(*[preds1.get(p, set()) for p in preds1.get(k, set())]) - {k} if preds1.get(k) else set() for k in K}
sib = {k: set().union(*[cites.get(p, set()) for p in preds1.get(k, set())]) - {k} if preds1.get(k) else set() for k in K}
kids = {k: cites.get(k, set()) - {k} for k in K}
fam_members = P.drop_duplicates("k_number").groupby("family").k_number.apply(set).to_dict()
famk = P.drop_duplicates("k_number").set_index("k_number").family

rels = {"pred": lambda k: preds1.get(k, set()) - {k}, "anc2": lambda k: anc2[k], "sib": lambda k: sib[k], "kid": lambda k: kids[k],
        "family": lambda k: fam_members.get(famk[k], set()) - {k}}
M = {r: {k: merged(fn(k)) for k in K} for r, fn in rels.items()}
for r in rels:
    X[f"fam_{r}_12m"] = [count(M[r][k][0], s, 12) for k, s in zip(X.k_number, X.start)]
    X[f"fam_{r}_design_12m"] = [count(M[r][k][1], s, 12) for k, s in zip(X.k_number, X.start)]
X["fam_family_36m"] = [count(M["family"][k][0], s, 36) for k, s in zip(X.k_number, X.start)]
X["fam_sib_n"] = X.k_number.map({k: len(sib[k]) for k in K}).astype(float)
X["fam_log_sib_36m_rate"] = np.log1p([count(M["sib"][k][0], s, 36) for k, s in zip(X.k_number, X.start)]) - np.log1p(X.fam_sib_n)

# market: same product code (any firm) and same parent + class
pc = X.k_number.map(f.product_code)
ev_code = ev.drop_duplicates(["code", "res_event_number"])
by_code = {c: np.sort(g.t.values) for c, g in ev_code.groupby("code")}
X["mkt_code_12m"] = [count(by_code.get(c, np.array([], dtype="datetime64[ns]")), s, 12) for c, s in zip(pc, X.start)]
spine_par = f.parent.reindex(ev.k_number).values
evs = ev.assign(parent=spine_par, cls=f.cls.reindex(ev.k_number).values).dropna(subset=["parent"]).drop_duplicates(["parent", "cls", "res_event_number"])
by_pc = {(p, c): np.sort(g.t.values) for (p, c), g in evs.groupby(["parent", "cls"])}
X["mkt_parent_cls_12m"] = [count(by_pc.get((p, c), np.array([], dtype="datetime64[ns]")), s, 12) if p != "Other" else np.nan
                           for p, c, s in zip(X.company, X.cls, X.start)]

# sponsor recall history across all FDA device recalls
STOP = {'inc', 'llc', 'ltd', 'corp', 'corporation', 'co', 'the', 'medical', 'usa', 'us', 'spine', 'spinal', 'orthopedics',
        'orthopaedics', 'international', 'group', 'company', 'technologies', 'technology', 'systems', 'surgical', 'sa', 'gmbh',
        'limited', 'ag', 'de', 'and', 'of', 'devices', 'device', 'holdings', 'america', 'north', 'solutions'}
def key(nm):
    nm = str(nm)
    par = companies.parent(nm)[0]
    if par and par != "Other": return "P:" + par
    w = [x for x in re.findall(r"[a-z0-9]+", nm.lower()) if x not in STOP and len(x) > 2]
    return "N:" + (w[0] if w else nm.lower())
fk = {n: key(n) for n in ev.firm.dropna().unique()}
evf = ev.assign(fkey=ev.firm.map(fk)).drop_duplicates(["fkey", "res_event_number"])
by_firm = {c: np.sort(g.t.values) for c, g in evf.groupby("fkey")}
by_firm_d = {c: np.sort(g[g.design].t.values) for c, g in evf.groupby("fkey")}
app = X.k_number.map(ref.applicant).fillna("")
akey = {a: key(a) for a in app.unique()}
X["co_key"] = app.map(akey)
for m in [12, 36]:
    X[f"co_all_{m}m"] = [count(by_firm.get(c, np.array([], dtype="datetime64[ns]")), s, m) for c, s in zip(X.co_key, X.start)]
X["co_all_design_36m"] = [count(by_firm_d.get(c, np.array([], dtype="datetime64[ns]")), s, 36) for c, s in zip(X.co_key, X.start)]
by_fc = {k: np.sort(g.t.values) for k, g in evf.drop_duplicates(["fkey", "code", "res_event_number"]).groupby(["fkey", "code"])}
X["co_code_36m"] = np.log1p([count(by_fc.get((c, pcode), np.array([], dtype="datetime64[ns]")), s, 36) for c, pcode, s in zip(X.co_key, pc, X.start)])
X["co_all_ever"] = [count(by_firm.get(c, np.array([], dtype="datetime64[ns]")), s, 400) for c, s in zip(X.co_key, X.start)]
for c in ["co_all_12m", "co_all_36m", "co_all_design_36m", "co_all_ever"]:
    X[c] = np.log1p(X[c])

# ---------------- evo: the device's own evolution ----------------
cit = E.merge(nodes[["applicant"]], left_on="subject", right_index=True, how="left")
cit["same"] = [bool(set(re.findall(r"[a-z0-9]{4,}", str(a).lower())) & set(re.findall(r"[a-z0-9]{4,}", str(ref.applicant.get(p, nodes.applicant.get(p, ""))).lower())))
               for a, p in zip(cit.applicant, cit.number)]
by_cited = {k: np.sort(g.s_date.dropna().values) for k, g in cit.groupby("number")}
by_cited_same = {k: np.sort(g[g.same].s_date.dropna().values) for k, g in cit.groupby("number")}
def cnt(arr, s, months):
    hi = np.datetime64(s); lo = np.datetime64(s - pd.DateOffset(months=months))
    return bisect_left(arr, hi) - bisect_left(arr, lo)
e0 = np.array([], dtype="datetime64[ns]")
X["evo_log_cited_ever"] = np.log1p([cnt(by_cited.get(k, e0), s, 600) for k, s in zip(X.k_number, X.start)])
X["evo_cited_12m"] = [cnt(by_cited.get(k, e0), s, 12) for k, s in zip(X.k_number, X.start)]
X["evo_same_mod_12m"] = [cnt(by_cited_same.get(k, e0), s, 12) for k, s in zip(X.k_number, X.start)]
X["evo_same_mod_ever"] = [cnt(by_cited_same.get(k, e0), s, 600) for k, s in zip(X.k_number, X.start)]
def since_last(arr, s):
    i = bisect_left(arr, np.datetime64(s)); return (s - pd.Timestamp(arr[i - 1])).days / 365.25 if i > 0 else np.nan
X["evo_years_since_mod"] = [since_last(by_cited_same.get(k, e0), s) for k, s in zip(X.k_number, X.start)]
# same device name cleared again by the same sponsor before s (a line being reworked)
nm = ref.device_name.fillna("").str.upper().str.replace(r"[^A-Z0-9 ]", " ", regex=True).str.split().str[:2].str.join(" ")
ap = ref.applicant.fillna("").str.upper().str.split().str[0]
rd_ = pd.to_datetime(ref.decision_date, errors="coerce")
grp = pd.DataFrame({"nm": nm, "ap": ap, "d": rd_}).dropna()
by_line = {k: np.sort(g.d.values) for k, g in grp.groupby(["ap", "nm"])}
X["evo_line_reclear_12m"] = [cnt(by_line.get((ap.get(k), nm.get(k)), e0), s, 12) for k, s in zip(X.k_number, X.start)]

# ---------------- MAUDE ----------------
mk = mk[mk.batch.isna() | ~mk.batch.fillna("").str.contains("remediation|CAPA|FDA-requested")]
mkk = mk.groupby(["k_number", "year"])[["n_reports", "malfunction", "injury", "n_retrospective", "n_instrument"]].sum()
mkk["impl"] = (mkk.n_reports - mkk.n_instrument - mkk.n_retrospective).clip(lower=0)
fmode = mk.groupby("k_number").family_mode.agg(lambda s: s.mode().iat[0] if s.notna().any() else np.nan)
mff = mf[mf.batch.isna()].groupby(["parent", "family", "year"]).n_reports.sum()
mfp = mf[mf.batch.isna()].groupby(["parent", "year"]).n_reports.sum()
kpar = X.k_number.map(f.parent)
prev = X.start.dt.year - 1
def mget(k, y, col):
    if y < 2015: return np.nan
    try: return mkk.loc[(k, y), col]
    except KeyError: return 0.0
X["mde_impl_prev_yr"] = [mget(k, y, "impl") for k, y in zip(X.k_number, prev)]
X["mde_malf_prev_yr"] = [mget(k, y, "malfunction") for k, y in zip(X.k_number, prev)]
X["mde_inj_prev_yr"] = [mget(k, y, "injury") for k, y in zip(X.k_number, prev)]
X["mde_impl_prev2_yr"] = [mget(k, y - 1, "impl") for k, y in zip(X.k_number, prev)]
cum = mkk.impl.groupby(level=0).cumsum()
def cget(k, y):
    if y < 2015: return np.nan
    s = cum.loc[k] if k in cum.index.get_level_values(0) else None
    if s is None: return 0.0
    s = s[s.index <= y]; return float(s.iloc[-1]) if len(s) else 0.0
X["mde_impl_cum"] = [cget(k, y) for k, y in zip(X.k_number, prev)]
X["mde_family_prev_yr"] = [mff.get((p, fmode.get(k), y), 0.0) if y >= 2015 and pd.notna(fmode.get(k)) else (np.nan if y < 2015 else 0.0)
                           for k, p, y in zip(X.k_number, kpar, prev)]
X["mde_parent_prev_yr"] = [mfp.get((p, y), 0.0) if y >= 2015 else np.nan for p, y in zip(kpar, prev)]
for c in [c for c in X.columns if c.startswith("mde_")]:
    X[c] = np.log1p(X[c])
X["mde_trend"] = X.mde_impl_prev_yr - X.mde_impl_prev2_yr
X["mde_any_prior"] = (X.mde_impl_cum > 0).astype(float).where(prev >= 2015)  # time-respecting: reports on file before s

X = X.copy()
X.to_csv(ROOT / "data/derived/p9_features.csv", index=False)
blocks = pd.Series({c: c.split("_")[0] for c in X.columns if re.match(r"^(base|lin|rev|des|fam|mkt|co|evo|mde)_", c) and c != "co_key"})
blocks.rename("block").rename_axis("feature").to_csv(ROOT / "data/derived/p9_feature_dictionary.csv")
print(X.shape, blocks.value_counts().to_dict())
print(X[[c for c in blocks.index]].describe().T[["count", "mean", "max"]].round(3).to_string())
