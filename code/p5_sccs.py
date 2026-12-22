"""Phase 5: recall cascades, self-controlled case series (SCCS).

Question: in the months after one of its predicates is recalled, is a spine device more likely to be recalled than at
other times in its own life? Each device is its own control, so stable traits (company, design, size of the installed
base) cancel out.
Cases: Phase 5 cohort clearances with at least one recall event after clearance (to 2026-08-24).
Observation: clearance date to 2026-08-24, by day. Events: the device's distinct recall events (res_event_number).
Windows around each recall event of a direct predicate (date p): pre-exposure [p-90, p) to catch reverse ordering,
immediate [p, p+30), later [p+30, p+365); overlaps resolved immediate > later > pre. Age bands adjust for time since
clearance (0-1, 1-2, 2-3, 3-5, 5-8, 8+ years).
Outcomes: all recall events; recall events not shared with a predicate's recall event (separate cascades).
Model: conditional Poisson (the SCCS likelihood), Newton-Raphson, 95% Wald intervals on the incidence rate ratio (IRR).
Outputs: data/results/p5_sccs.csv (IRRs), data/results/p5_sccs_relative_timing.csv (event counts by month relative to the nearest
predicate recall, for the figure), data/results/p5_sccs_summary.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
END = pd.Timestamp("2026-08-24")
AGE_EDGES = np.array([0, 1, 2, 3, 5, 8, 99]) * 365.25
WIN = ["baseline", "pre-exposure (90 days before)", "immediate (days 0-29)", "later (days 30-364)"]

P = pd.read_csv(ROOT / "data/derived/p5_panel.csv")
f = pd.read_csv(ROOT / "data/results/clearance_features_20260925.csv", parse_dates=["decision_date"]).set_index("k_number")
rec = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
ev = rec.groupby(["k_number", "res_event_number"]).event_date_initiated.min().reset_index()
by_k = {k: g for k, g in ev.groupby("k_number")}
preds = pd.read_csv(ROOT / "data/derived/graph_edges.csv").groupby("subject").number.apply(set)

rows, timing = [], []
n_cases = n_exposed = 0
for k in P.k_number.unique():
    d0 = f.loc[k, "decision_date"]
    own = by_k.get(k)
    if own is None:
        continue
    own = own[(own.event_date_initiated >= d0) & (own.event_date_initiated <= END)]
    if not len(own):
        continue
    n_cases += 1
    T = (END - d0).days + 1
    pe = pd.concat([by_k[p] for p in preds.get(k, set()) if p in by_k] or [ev.iloc[:0]])
    pev = set(pe.res_event_number)
    win = np.zeros(T, dtype=int)
    pdays = sorted({(x - d0).days for x in pe.event_date_initiated})
    for p in pdays:  # lowest precedence first
        win[max(p - 90, 0):max(min(p, T), 0)] = np.maximum(win[max(p - 90, 0):max(min(p, T), 0)], 1)
    for p in pdays:
        lo, hi = max(p + 30, 0), min(p + 365, T)
        if lo < hi:
            win[lo:hi] = np.maximum(win[lo:hi], 2) * 0 + np.where(win[lo:hi] == 3, 3, 2)
    for p in pdays:
        lo, hi = max(p, 0), min(p + 30, T)
        if lo < hi:
            win[lo:hi] = 3
    n_exposed += int((win > 0).any())
    wcol = np.select([win == 0, win == 1, win == 3, win == 2], [0, 1, 2, 3])  # window code -> column index in WIN (1 pre, 2 later, 3 immediate)
    age = np.searchsorted(AGE_EDGES, np.arange(T), side="right") - 1
    ev_day = np.zeros(T, int)
    ev_day_nj = np.zeros(T, int)
    for _, e in own.iterrows():
        t = (e.event_date_initiated - d0).days
        ev_day[t] += 1
        ev_day_nj[t] += int(e.res_event_number not in pev)
        if pdays:  # timing relative to the nearest predicate recall
            rel = min(pdays, key=lambda p: abs(t - p))
            timing.append(dict(k_number=k, rel_days=t - rel, joint=e.res_event_number in pev))
    df = pd.DataFrame({"w": wcol, "a": age, "y": ev_day, "y_nj": ev_day_nj})
    g = df.groupby(["w", "a"]).agg(days=("y", "size"), y=("y", "sum"), y_nj=("y_nj", "sum")).reset_index()
    g["case"] = k
    rows.append(g)
D = pd.concat(rows, ignore_index=True)


def cpoisson(D, ycol):
    """Conditional Poisson (SCCS) by Newton-Raphson. Returns IRRs with 95% intervals."""
    D = D[D.groupby("case")[ycol].transform("sum") > 0]
    X = np.column_stack([(D.w == j).astype(float) for j in (1, 2, 3)] + [(D.a == j).astype(float) for j in range(1, len(AGE_EDGES) - 1)])
    names = WIN[1:] + [f"age band {j}" for j in range(1, len(AGE_EDGES) - 1)]
    keep = (X * D[ycol].values[:, None]).sum(0) > 0  # drop windows with no events for this outcome (IRR not estimable)
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    y, off, grp = D[ycol].values.astype(float), np.log(D.days.values), pd.factorize(D.case)[0]
    ng = np.bincount(grp, weights=y)
    b = np.zeros(X.shape[1])
    for _ in range(300):
        eta = X @ b + off
        w = np.exp(eta - pd.Series(eta).groupby(grp).transform("max").values)
        S = np.bincount(grp, weights=w)
        pi = w / S[grp]
        m = np.zeros((len(ng), X.shape[1]))
        np.add.at(m, grp, pi[:, None] * X)
        grad = X.T @ y - (ng[:, None] * m).sum(0)
        H = np.zeros((X.shape[1], X.shape[1]))
        for g in np.unique(grp):
            i = grp == g
            Xi, pii = X[i], pi[i]
            H -= ng[g] * ((Xi * pii[:, None]).T @ Xi - np.outer(m[g], m[g]))
        step = np.linalg.solve(H - 1e-9 * np.eye(len(b)), grad)
        step = step / max(1.0, np.abs(step).max())  # damped Newton: at most 1 log unit per iteration
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    events = {n: int(D.loc[X[:, j] > 0, ycol].sum()) for j, n in enumerate(names)}
    return pd.DataFrame({"term": names, "irr": np.exp(b), "lo95": np.exp(b - 1.96 * se), "hi95": np.exp(b + 1.96 * se),
                         "events_in_window": [events[n] for n in names]}), int(y.sum()), int((ng > 0).sum())


out = []
summ = {"cases": n_cases, "cases_with_predicate_recall_window": n_exposed}
for ycol, lab in [("y", "all recall events"), ("y_nj", "recall events not shared with a predicate")]:
    t, n_ev, n_c = cpoisson(D, ycol)
    t.insert(0, "outcome", lab)
    out.append(t)
    summ[lab] = {"events": n_ev, "cases": n_c}
R = pd.concat(out)
R.round(3).to_csv(ROOT / "data/results/p5_sccs.csv", index=False)
tm = pd.DataFrame(timing)
tm["rel_month"] = np.floor(tm.rel_days / 30.44).astype(int)
tm[tm.rel_month.between(-24, 24)].groupby(["rel_month", "joint"]).size().unstack(fill_value=0).to_csv(ROOT / "data/results/p5_sccs_relative_timing.csv")
summ["events_same_day_or_within_30d_after"] = int(((tm.rel_days >= 0) & (tm.rel_days < 30)).sum())
json.dump(summ, open(ROOT / "data/results/p5_sccs_summary.json", "w"), indent=1)
print(json.dumps(summ))
print(R[~R.term.str.startswith("age")].round(2).to_string(index=False))
