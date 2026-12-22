"""Phase 8: would review triggered along the lineage have found recalls? A retrospective simulation.

Alert rule: when any device is recalled (FDA recall event, date t), flag every spine clearance in the cohort that cites it
as a direct predicate (generation 1; optionally also the clearances that cite those, generation 2) and was cleared
before t. The alert window is (t, t + W months]. Overlapping windows on one device merge.
Outcome: separate recall events of the flagged device, meaning recall events that do not share an FDA event number
with any recall of its generation-1 or generation-2 ancestors (a joint recall is already caught by the recall itself).
The same outcome definition is used everywhere, so observed and expected are comparable.
Expected: device-months outside any alert window give recall rates by stratum (years since clearance x calendar period
x device class); expected = window months x stratum rate. SIR = observed / expected with an exact Poisson 95% interval,
and a lineage-family bootstrap (1,000 resamples) for the key variants.
Company split: an alert is other-company when the recalled device and the flagged clearance share no distinctive
applicant-name word and either their September 2026 parents differ or both sit in the 'Other' (small company) bucket;
otherwise same-company.
Cohort: the 3,673 hazard-cohort clearances (2005-2025), followed to 2026-08-24.
Outputs: data/results/p8_lineage_alert.csv (all variants), data/results/p8_lineage_alert_summary.json (key variants with family bootstrap, 1,000 resamples)."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
END = pd.Timestamp("2026-08-24")
STOP = {'inc', 'llc', 'ltd', 'corp', 'corporation', 'co', 'the', 'medical', 'usa', 'spine', 'spinal', 'orthopedics',
        'orthopaedics', 'international', 'group', 'company', 'technologies', 'systems', 'surgical', 'sa', 'gmbh', 'limited'}
core = lambda a: {w for w in re.findall(r'[a-z0-9]+', str(a).lower()) if w not in STOP and len(w) > 2}
mi = lambda d: (d.year - 2000) * 12 + d.month - 1  # month index

P = pd.read_csv(ROOT / "data/derived/p6_panel.csv").drop_duplicates("k_number").set_index("k_number")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
nodes = pd.read_csv(ROOT / "data/derived/graph_nodes.csv").set_index("number")
ref = pd.read_csv(ROOT / "data/derived/k510_reference_20260923.csv", dtype=str).set_index("k_number")
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
lab = rec.root_cause.fillna("").str.contains("label", case=False)
rec["design"] = rec.root_cause.fillna("").str.contains("design", case=False) & ~lab
ev = rec.groupby(["k_number", "res_event_number"]).agg(t=("event_date_initiated", "min"), design=("design", "any")).reset_index()

C = P.index.tolist()
dec = f.decision_date.reindex(C)
cls = P.cls
app = lambda k: ref.applicant.get(k, nodes.applicant.get(k, ""))
par = lambda k: nodes.parent.get(k, None)
preds1 = E.groupby("subject").number.apply(set).to_dict()
cites = E.groupby("number").subject.apply(set).to_dict()  # predicate -> clearances citing it
Cset = set(C)

# generation-1 and generation-2 ancestors of each cohort clearance (for the joint-recall exclusion and gen-2 alerts)
anc1 = {k: preds1.get(k, set()) for k in C}
anc2 = {k: set().union(*[preds1.get(p, set()) for p in anc1[k]]) if anc1[k] else set() for k in C}
ev_by_k = {k: g for k, g in ev.groupby("k_number")}
anc_events = {k: set().union(*[set(ev_by_k[a].res_event_number) for a in (anc1[k] | anc2[k]) if a in ev_by_k]) if (anc1[k] | anc2[k]) else set() for k in C}

# outcome events: separate recall events of each cohort device after clearance
out_ev = {}
for k in C:
    g = ev_by_k.get(k)
    if g is None:
        out_ev[k] = []
        continue
    g = g[(g.t >= dec[k]) & (g.t <= END) & ~g.res_event_number.isin(anc_events[k])]
    out_ev[k] = [mi(t) for t in g.t]
end_m = mi(END)


def other_company(p, k):
    shared = bool(core(app(p)) & core(app(k)))
    pp, pk = par(p), par(k)
    return (not shared) and (pp != pk or pp == "Other")


def alerts(trigger="any", gens=(1,), W=12, company="all"):
    """Return {device: set(window months)} and the count of (trigger, device) alerts."""
    win, n_alert = {k: set() for k in C}, 0
    for _, r in ev.iterrows():
        if trigger == "design" and not r.design:
            continue
        p, t = r.k_number, r.t
        if t > END:
            continue
        kids = set()
        if 1 in gens:
            kids |= cites.get(p, set()) & Cset
        if 2 in gens:
            for q in cites.get(p, set()):
                kids |= cites.get(q, set()) & Cset
        for k in kids:
            if k == p or dec[k] >= t:
                continue
            g = ev_by_k.get(k)
            if g is not None and r.res_event_number in set(g.res_event_number):
                continue  # recalled in the same event: already caught
            if company != "all" and (other_company(p, k) != (company == "other")):
                continue
            m0 = mi(t) + 1
            months = set(range(m0, min(m0 + W, end_m + 1)))
            if months:
                win[k] |= months
                n_alert += 1
    return win, n_alert


# device-month grid with strata
AGE = [0, 12, 24, 36, 60, 96, 10 ** 6]
def cal(m):
    y = 2000 + m // 12
    return 0 if y < 2010 else 1 if y < 2015 else 2 if y < 2020 else 3


def evaluate(win, keys=None):
    keys = C if keys is None else keys
    rows = []
    for k in keys:
        m_start = mi(dec[k])
        evs = out_ev[k]
        for m in range(m_start, end_m + 1):
            age = m - m_start
            a = next(i for i in range(len(AGE) - 1) if AGE[i] <= age < AGE[i + 1])
            rows.append((k, a, cal(m), cls[k], m in win[k], evs.count(m)))
    return pd.DataFrame(rows, columns=["k", "age", "cal", "cls", "inwin", "y"])


def summarise(G):
    out = G[~G.inwin].groupby(["age", "cal", "cls"]).agg(y=("y", "sum"), n=("y", "size"))
    rate = (out.y / out.n).rename("rate")
    w = G[G.inwin].join(rate, on=["age", "cal", "cls"])
    O, Ex = int(w.y.sum()), float(w.rate.fillna(0).sum())
    lo = chi2.ppf(0.025, 2 * O) / 2 if O > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * O + 2) / 2
    return O, Ex, (O / Ex if Ex else np.nan), lo / Ex if Ex else np.nan, hi / Ex if Ex else np.nan, int(G.inwin.sum()), int(G.y.sum())


rows = []
for trig in ["any", "design"]:
    for gens in [(1,), (1, 2)]:
        for W in [6, 12]:
            for comp in ["all", "same", "other"]:
                win, n_alert = alerts(trig, gens, W, comp)
                G = evaluate(win)
                O, Ex, sir, lo, hi, wm, tot = summarise(G)
                devices = sum(1 for k in C if win[k])
                rows.append(dict(trigger=trig, generations="1" if gens == (1,) else "1-2", window_months=W, company=comp,
                                 alerts=n_alert, devices_flagged=devices, window_device_years=round(wm / 12, 1),
                                 observed=O, expected=round(Ex, 1), sir=round(sir, 2), sir_lo95=round(lo, 2), sir_hi95=round(hi, 2),
                                 excess=round(O - Ex, 1), share_of_all_separate_recalls_pct=round(100 * O / tot, 1),
                                 total_separate_recalls=tot, alerts_per_recall_found=round(n_alert / O, 1) if O else None,
                                 alerts_per_excess_recall=round(n_alert / (O - Ex), 1) if O > Ex else None))
                print(rows[-1]["trigger"], rows[-1]["generations"], W, comp, "O", O, "E", round(Ex, 1), "SIR", round(sir, 2), f"({lo:.2f}-{hi:.2f})", "alerts", n_alert)
R = pd.DataFrame(rows)
R.to_csv(ROOT / "data/results/p8_lineage_alert.csv", index=False)

# family bootstrap of the SIR for the key variants
fam = P.family.reindex(C)
fams = fam.unique()
rng = np.random.default_rng(20260930)
KEY = [("any", (1,), 12, "all"), ("any", (1,), 12, "same"), ("any", (1,), 12, "other"), ("design", (1,), 12, "all"),
       ("any", (1, 2), 12, "all"), ("any", (1, 2), 12, "other")]
summary = {}
for trig, gens, W, comp in KEY:
    win, _ = alerts(trig, gens, W, comp)
    G = evaluate(win)
    G["fam"] = G.k.map(fam)
    byf = {fm: G[G.fam == fm] for fm in fams}
    boots = []
    for _ in range(1000):
        S = pd.concat([byf[fm] for fm in rng.choice(fams, len(fams), replace=True)], ignore_index=True)
        O, Ex, sir, *_ = summarise(S)
        if Ex > 0 and np.isfinite(sir):
            boots.append(sir)
    key = f"{trig}|gen{'1' if gens == (1,) else '1-2'}|{W}m|{comp}"
    row = R[(R.trigger == trig) & (R.generations == ("1" if gens == (1,) else "1-2")) & (R.window_months == W) & (R.company == comp)].iloc[0].to_dict()
    row["sir_boot95"] = [round(float(np.quantile(boots, 0.025)), 2), round(float(np.quantile(boots, 0.975)), 2)]
    summary[key] = {k: (v.item() if isinstance(v, (np.integer, np.floating)) else v) for k, v in row.items()}
    print(key, "SIR", row["sir"], "boot", row["sir_boot95"])
json.dump(summary, open(ROOT / "data/results/p8_lineage_alert_summary.json", "w"), indent=1, default=str)
