"""Exhibits of the article, drawn at print size: two-column
figures 5-7 in wide, black lettering, no titles or footnotes inside a figure, no panel letters on two-panel figures (the
legends say upper and lower, or left and right). Paired figures are single multipanel figures, from the same inputs as the
phase figures (p2_figures, p4_lineage_tree, p5_figures, p6_speccurve, p9_figures); Table 3 is built as one table.
  Figure 1  upper, every interbody clearance that traces to a cage PMA; lower, the full ancestry of one recent cervical cage
  Figure 2  left, share citing a recalled predicate by class; right, cross-company, recalled-predicate and clinical-data trends
  Figure 3  upper, hazard ratios by the recall history of the predicate across outcomes; lower, the design-recall estimate
            across specifications, with E-values
  Figure 4  recall timing relative to the predicate's recall (data/results/p5_sccs_relative_timing.csv)
  Figure 5  screens at clearance (data/results/p9_screens.csv) and watch lists after clearance (rolling-origin predictions)
  Supplementary Figs. 1-3  depth by class, specification curve (data/results/p6_speccurve.csv), prediction gains
  Table 3   rows at clearance, with intervals from resampling lineage families (data/results/p9_bootstrap.csv)
Outputs: data/results/figures/Figure1-5 and SupplementaryFig1-3 (.png 300 dpi, .tif 600 dpi LZW),
data/results/fig_jns_*.png, data/results/p10_figure1b_facts.json, data/results/p10_table3_at_clearance.csv.
Usage: python code/p10_exhibits.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/results"
DST = ROOT / "data/results/figures"
DST.mkdir(parents=True, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a9a8a3"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
# Print style: drawn at the printed size (two-column figures 5-7 in wide), black lettering, 7.5-8 pt text.
PRINT = {"font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelcolor": "black", "xtick.color": "black",
         "ytick.color": "black", "text.color": "black", "axes.edgecolor": "#bdbcb8", "axes.linewidth": 0.6,
         "xtick.major.size": 3, "ytick.major.size": 3, "axes.facecolor": "white", "figure.facecolor": "white",
         "savefig.facecolor": "white"}


def head(ax, letter, t=None, sub=None):
    """Draws nothing: the figures carry no titles or captions inside them, and a two-panel figure carries no panel letters
    (the legend says left and right, or upper and lower). The arguments stay so each call still says what its panel
    shows."""


def save(fig, name, **kw):
    fig.savefig(OUT / f"fig_jns_{name.lower()}.png", dpi=200, **kw)
    fig.savefig(DST / f"{name}.png", dpi=300, **kw)
    fig.savefig(DST / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"}, **kw)
    plt.close(fig)
    print("wrote", name)


feat = pd.read_csv(OUT / "clearance_features_20260925.csv", parse_dates=["decision_date"])
recalls = pd.read_csv(ROOT / "data/derived/recalls_by_k_20260925.csv", parse_dates=["event_date_initiated"])
first_recall = recalls.groupby("k_number").event_date_initiated.min()


# ---------------------------------------------------------------- Figure 1
def cage(ax):
    c = feat[feat.cls.isin(["Cervical interbody", "Lumbar interbody"]) & feat.has_pdf & (feat.n_pred > 0) & feat.root_pma].copy()
    c["recalled"] = c.k_number.map(first_recall).ge(c.decision_date).fillna(False)
    rng = np.random.default_rng(7)
    x = c.decision_date.dt.year + c.decision_date.dt.dayofyear / 366
    y = c.gen_long + rng.uniform(-0.3, 0.3, len(c))
    ax.scatter(x[~c.recalled], y[~c.recalled], s=4, color=BLUE, alpha=0.35, lw=0, label="Not recalled")
    ax.scatter(x[c.recalled], y[c.recalled], s=10, color=ORANGE, edgecolors="white", linewidths=0.4, label="Recalled after clearance", zorder=3)
    med = c.groupby("year").gen_long.median()
    med = med[c.groupby("year").size() >= 10]
    ax.plot(med.index + 0.5, med.values, color="black", lw=1.4, label="Median generation by year")
    ax.scatter(np.linspace(1996.5, 2002.5, 6), np.zeros(6), marker="D", s=22, color=GREEN, zorder=4, label="Six cage PMAs, 1996-2002")
    ax.annotate("Cages reclassified from PMA\nto 510(k), 2007", xy=(2007.5, 1), xytext=(2006.6, 7), fontsize=7.5, ha="right",
                arrowprops=dict(arrowstyle="-", color="black", lw=0.6))
    slope = np.polyfit(med.index.values.astype(float), med.values, 1)[0]
    ax.set_xlim(1993, 2027); ax.set_xticks([t for t in XTICKS if 1993 <= t <= 2027]); ax.set_ylim(-1.5, 38)  # panel A spans its own data
    ax.set_xlabel("Clearance date"); ax.set_ylabel("Generations from the oldest ancestor")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5, markerscale=1.4, labelspacing=0.7, borderaxespad=0.6)
    head(ax, "A", "Six cages, three decades, one family",
         f"{len(c):,} cervical and lumbar interbody clearances that trace to a cage PMA; the median adds {slope:.1f} generations "
         f"a year. {100 * c.recalled.mean():.1f}% were later recalled.")


def ancestry(ax):
    e = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
    n = pd.read_csv(ROOT / "data/derived/graph_nodes.csv").set_index("number")
    f = feat
    G = nx.DiGraph(); G.add_edges_from(zip(e.subject, e.number))
    cand = f[(f.cls == "Cervical interbody") & f.year.between(2024, 2025) & f.n_ancestors.between(80, 220) & f.root_pma]
    k = cand.sort_values(["gen_long", "n_ancestors"], ascending=False).k_number.iloc[0]
    sub = G.subgraph(nx.descendants(G, k) | {k}).copy()
    d0 = n.decision_date.get(k)
    dates = {v: pd.to_datetime(n.decision_date.get(v), errors="coerce") for v in sub}
    x = {v: (dates[v].year + dates[v].dayofyear / 366) if pd.notna(dates[v]) else np.nan for v in sub}
    depth = {k: 0}  # longest path (generations) from the new clearance to each ancestor
    for v in nx.topological_sort(sub):
        for w in sub.successors(v):
            if v in depth:
                depth[w] = max(depth.get(w, 0), depth[v] + 1)
    rng = np.random.default_rng(3)
    y = {v: depth[v] + rng.uniform(-0.35, 0.35) for v in sorted(sub)}  # sorted: the jitter must not depend on set order
    for u, v in sorted(sub.edges()):
        if np.isfinite(x[u]) and np.isfinite(x[v]):
            ax.plot([x[u], x[v]], [y[u], y[v]], color=GRID, lw=0.4, zorder=1)
    kind = {}
    for v in sub:
        if v == k:
            kind[v] = "subject"
        elif str(v).startswith("P"):
            kind[v] = "pma"
        elif v in first_recall.index and first_recall[v] < pd.to_datetime(d0):
            kind[v] = "recalled"
        else:
            kind[v] = "other"
    style = {"other": (GRID, 8, "Ancestor"), "recalled": (ORANGE, 14, "Ancestor recalled before the new clearance"),
             "pma": (GREEN, 30, "PMA root (1996-2002 cage approvals)"), "subject": (BLUE, 55, "New clearance (2024-2025)")}
    for kk, (col, s, lab) in style.items():
        vs = [v for v in sorted(sub) if kind[v] == kk and np.isfinite(x[v])]
        ax.scatter([x[v] for v in vs], [y[v] for v in vs], s=s, color=col, edgecolors="white" if kk != "other" else "#c9c8c3",
                   linewidths=0.6, zorder=3 if kk != "other" else 2, label=f"{lab} (n={len(vs)})")
    ax.set_ylim(22.8, -0.8)  # inverted: generation 0 at the top, fitted to the tree
    ax.set_xlim(*XLIM); ax.set_xticks(XTICKS)
    ax.set_ylabel("Generations back from the new clearance"); ax.set_xlabel("FDA decision year")
    ax.grid(False)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, markerscale=1.3, labelspacing=0.7, borderaxespad=0.6)  # clear of every point and link; matches panel A
    n_rec = sum(1 for v in sub if kind[v] == "recalled")
    json.dump({"ancestors": sub.number_of_nodes() - 1, "generations_deep": max(depth.values()), "recalled_before": n_rec,
               "pma_roots_plotted": sum(1 for v in sub if kind[v] == "pma" and np.isfinite(x[v]))}, open(OUT / "p10_figure1b_facts.json", "w"))
    head(ax, "B", f"One new cervical cage rests on {sub.number_of_nodes() - 1} earlier devices",
         f"Its full predicate ancestry, {max(depth.values())} generations deep; {n_rec} ancestors had been recalled before it was cleared")


# time axis: every point inside (ancestors from 1979.9, clearances to August 2026), ticks 1985-2025; panel A runs 1993-2027
XLIM, XTICKS = (1979, 2028), [1985, 1995, 2005, 2015, 2025]
with plt.rc_context(PRINT):
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 7))  # print width
    cage(a); ancestry(b)
    fig.tight_layout(h_pad=1.0)
    save(fig, "Figure1", bbox_inches="tight", pad_inches=0.03)


# ---------------------------------------------------------------- Figure 2
cls = pd.read_csv(OUT / "p2_class_table.csv", index_col=0)
yr = pd.read_csv(OUT / "p2_year_trends.csv", index_col=0)
with plt.rc_context(PRINT):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3.1), gridspec_kw={"width_ratios": [1, 1.05]})  # print width
    c4 = cls.sort_values("pred_recalled_before_2005on_pct")
    yy = range(len(c4))
    cols4 = ["#555555" if k == "All spine" else ORANGE for k in c4.index]  # the all-spine row is a reference, not a class
    a.hlines(yy, c4.pred_recalled_before_2005on_lo90, c4.pred_recalled_before_2005on_hi90, colors=cols4, lw=1.4, alpha=0.5)
    a.scatter(c4.pred_recalled_before_2005on_pct, list(yy), s=22, c=cols4, edgecolors="white", linewidths=1, zorder=3)
    for i, v in enumerate(c4.pred_recalled_before_2005on_pct):
        a.text(c4.pred_recalled_before_2005on_hi90.iloc[i] + 0.8, i, f"{v:.0f}%", va="center", fontsize=7.5)
    a.set_yticks(list(yy), c4.index)
    a.set_xlim(0, 45); a.set_xlabel("% citing a predicate recalled\nbefore the clearance (90% interval)")
    a.grid(False)
    head(a, "A", "About one in five spine clearances leans on a recalled predicate",
         "Clearances decided 2005-2026 with a documented predicate, by device class")
    t = yr[yr.index >= 2005]
    for col, colr, lab in [("cross_company_any", BLUE, "Cites another\ncompany's device"),
                           ("pred_recalled_before_2005on", ORANGE, "Cites a recalled\npredicate"),
                           ("clinical_any", GREEN, "Describes\nclinical data")]:
        b.fill_between(t.index, t[f"{col}_lo90"], t[f"{col}_hi90"], color=colr, alpha=0.12, lw=0)
        b.plot(t.index, t[f"{col}_pct"], color=colr, lw=1.4)
        b.text(t.index[-1] + 0.5, t[f"{col}_pct"].iloc[-1], lab, fontsize=7.5, va="center", linespacing=1.1)
    b.set_ylim(0, 100); b.set_xlim(2005, 2035); b.set_ylabel("% of clearances"); b.set_xticks(range(2005, 2027, 5))
    b.grid(False)
    b.spines["bottom"].set_bounds(2005, 2026)  # the axis stops at the data; the line labels sit beyond it
    head(b, "B", "Cross-company inheritance rose while clinical data stayed rare", "By decision year; bands are 90% intervals")
    fig.tight_layout(w_pad=1.2)
    save(fig, "Figure2", bbox_inches="tight", pad_inches=0.03)


# ---------------------------------------------------------------- Figure 3
def log_axis(ax, lo, hi, ticks):
    ax.axvline(1, color="#555555", lw=0.7)
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.set_xlim(lo, hi)


# Stacked at print width: side by side, the row labels and the two number columns leave no room for the plots.
with plt.rc_context(PRINT):
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 6.6), gridspec_kw={"height_ratios": [1, 1.3]})
    groups = [("rec_before_design", "Design recall before clearance (FDA rule)", ORANGE),
              ("rec_before_other", "Another recall before clearance", BLUE),
              ("rec_after_only", "Recalled only after clearance (negative control)", GREY)]
    fits = [("p5_y_any_normal_full", "All first recalls", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_y_nonjoint_normal_full", "Recalls not shared with a predicate", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_y_design_normal_full", "Design-caused recalls", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_y_label_normal_full", "Labeling recalls", "hazard_ratios", "hr_unit_median", "hr_unit_90"),
            ("p5_maude", "MAUDE malfunction reports (rate ratio)", "rate_ratios", "rr", "rr_90")]
    ylab, yt, y = [], [], 0
    for fit, lab, key, med, iv in fits[::-1]:
        res = json.load(open(OUT / f"{fit}.json"))[key]
        for j, (cov, glab, col) in enumerate(groups[::-1]):
            r = res[cov]
            a.hlines(y + j * 0.27, r[iv][0], r[iv][1], color=col, lw=1.4, alpha=0.55)
            a.scatter([r[med]], [y + j * 0.27], s=16, color=col, edgecolors="white", linewidths=0.8, zorder=3,
                      label=glab if fit == fits[0][0] else None)
        yt.append(y + 0.27); ylab.append(lab)
        y += 1.2
    log_axis(a, 0.22, 10, [0.25, 0.5, 1, 2, 4, 8])
    a.set_yticks(yt, ylab)
    a.set_xlabel("Ratio vs devices whose predicates were never recalled (90% interval, log scale)")
    h, l = a.get_legend_handles_labels()
    a.legend(h[::-1], l[::-1], frameon=False, loc="upper center", bbox_to_anchor=(0.62, -0.19), ncol=3, fontsize=7.5,
             markerscale=1.6, title="The predicate had:", title_fontsize=7.5, columnspacing=1.2, handletextpad=0.3)
    head(a, "A", "Recall risk runs in device families",
         "Adjusted for device age, calendar time, class, company, sponsor experience and other lineage features")

    ev = pd.read_csv(OUT / "p6_evalues.csv").set_index(["fit", "exposure"])
    specs = [  # label, fit, term, E-value row (exposure) or None
        ("Main model (Table 2)", "p5_y_any_normal_full", "rec_before_design", "design recall"),
        ("+ popularity, catalog breadth, company\nrecall history, lineage family", "p6_adj_y_any_normal_full", "rec_before_design", "design recall"),
        ("Same, horseshoe prior", "p6_adj_y_any_default_full", "rec_before_design", "design recall"),
        ("Same, separate recalls", "p6_adj_y_nonjoint_normal_full", "rec_before_design", "design recall"),
        ("Same, separate recalls, horseshoe prior", "p6_adj_y_nonjoint_default_full", "rec_before_design", "design recall"),
        ("Strict design codes", "p6_strict_y_any_normal_full", "rec_before_design_strict", "strict design recall"),
        ("Recall text confirms a design fault", "p6_verified_y_any_normal_full", "rec_before_design_verified", "confirmed design recall"),
        ("Same, separate recalls", "p6_verified_y_nonjoint_normal_full", "rec_before_design_verified", "confirmed design recall"),
        ("Years 0-2 after clearance", "p6_agesplit_y_any_normal_full", "design_age0_2", None),
        ("Years 2-5 after clearance", "p6_agesplit_y_any_normal_full", "design_age2_5", None),
        ("After year 5 (4 exposed recalls)", "p6_agesplit_y_any_normal_full", "design_age5p", None),
        ("Landmark: unrecalled at year 5 (57 events)", "p6_landmark_y_any_normal_full", "rec_before_design", None),
    ]
    rows = []
    n = len(specs)
    txt = mtransforms.blended_transform_factory(b.transAxes, b.transData)
    for i, (lab, fit, term, exp) in enumerate(specs):
        r = json.load(open(OUT / f"{fit}.json"))["hazard_ratios"][term]
        yy = n - 1 - i + (0 if i < 8 else -0.6)  # a gap before the time-since-clearance rows
        b.hlines(yy, r["hr_unit_90"][0], r["hr_unit_90"][1], color=ORANGE, lw=1.4, alpha=0.55)
        b.scatter([r["hr_unit_median"]], [yy], s=16, color=ORANGE, edgecolors="white", linewidths=0.8, zorder=3)
        hr_s = f"{r['hr_unit_median']:.2f} ({r['hr_unit_90'][0]:.2f}-{r['hr_unit_90'][1]:.2f})"
        e_s = f"{ev.loc[(fit, exp)].e_point:.2f} / {ev.loc[(fit, exp)].e_lower:.2f}" if exp else ""
        b.text(1.03, yy, hr_s, transform=txt, va="center", fontsize=7.5)
        b.text(1.36, yy, e_s, transform=txt, va="center", fontsize=7.5)
        rows.append((lab, yy))
    b.text(1.03, n - 0.2, "Hazard ratio\n(90% interval)", transform=txt, fontsize=7.5, va="bottom")
    b.text(1.36, n - 0.2, "E-value\n(point / bound)", transform=txt, fontsize=7.5, va="bottom")
    b.axhline(3.2, color="#555555", lw=0.5, ls=(0, (2, 2)))  # between the specification rows and the time-since-clearance rows
    log_axis(b, 0.3, 6, [0.5, 1, 2, 4])
    b.set_yticks([yy for _, yy in rows], [lab for lab, _ in rows])
    b.set_ylim(-1.3, n - 0.3 + 0.7)
    b.set_xlabel("Hazard ratio, design-recalled predicate vs no recall (90% interval, log scale)")
    head(b, "B", "The design-recall estimate across specifications", "First recalls, clearances decided 2005-2025; below the dashed line, follow-up split by time since clearance")
    fig.subplots_adjust(left=0.36, right=0.7, top=0.98, bottom=0.07, hspace=0.5)
    save(fig, "Figure3", bbox_inches="tight", pad_inches=0.03)  # crop to content so no label is clipped

# ---------------------------------------------------------------- Figure 4 (from the phase 5 cascade figure, at print width)
t = pd.read_csv(OUT / "p5_sccs_relative_timing.csv").set_index("rel_month").reindex(range(-24, 25), fill_value=0)
t.columns = [c.lower() for c in t.columns]
with plt.rc_context(PRINT):
    fig, ax = plt.subplots(figsize=(7, 2.9))
    ax.bar(t.index, t["false"], width=0.8, color=BLUE, label="Separate recall of the device")
    ax.bar(t.index, t["true"], bottom=t["false"], width=0.8, color=ORANGE, label="Same recall event as its predicate")
    ax.axvline(-0.5, color="#555555", lw=0.7, ls=(0, (3, 3)))
    top = (t["false"] + t["true"]).max()
    ax.text(0.6, top * 0.97, f"{int(t.loc[0, 'true'])} joint recalls\nin the same month", fontsize=7.5, va="top")
    ax.set_xlim(-24.8, 24.8)
    ax.set_xlabel("Months from the nearest recall of one of the device's predicates")
    ax.set_ylabel("Device recall events")
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "Figure4", bbox_inches="tight", pad_inches=0.03)


# ---------------------------------------------------------------- Figure 5 (from the phase 9 screens figure, at print width)
S5 = pd.read_csv(OUT / "p9_screens.csv")
order5 = [("FDA draft rule: predicate with a design recall", "FDA draft rule\n(design-recalled predicate)"),
          ("Any predicate recall before clearance", "Any recalled predicate"),
          ("Maker's recall record, same number flagged as the FDA rule", "Maker's recall record\n(same number flagged)"),
          ("FDA rule or maker's recall record", "FDA rule or\nmaker's record")]
X5 = pd.read_csv(ROOT / "data/derived/p9_features.csv", usecols=["calyear"])
yr5 = X5.calyear.values[X5.calyear.between(2020, 2025).values]
TIE5 = np.random.default_rng(20261118).random(len(yr5))  # the tie order of code/p12_watch_yearly.py
O5 = pd.read_csv(ROOT / "data/derived/p9_outcomes.csv")
M5 = pd.read_csv(ROOT / "data/derived/p9_maude_monthly.csv", usecols=["mm_k_12m"])
Z5 = np.load(ROOT / "data/derived/p9_rolling_pred_y_clin_read_mm.npz")
m5 = X5.calyear.between(2020, 2025).values
y5 = O5.y_clin_read.values[m5]


def year_rank(p):
    """Each device-year's place within its own year, from the highest predicted risk down, as a share of that year's
    device-years (ties in the order of code/p12_watch_yearly.py)."""
    r = np.empty(len(p))
    for t in np.unique(yr5):
        ix = np.where(yr5 == t)[0]
        order = np.lexsort((TIE5[ix], -p[ix]))
        r[ix[order]] = (np.arange(len(ix)) + 1) / len(ix)
    return r


def caught(p):
    """Share watched each year and share of recalls caught, as the yearly list grows from the highest risk down."""
    r = year_rank(p); o = np.argsort(r, kind="stable")
    return np.r_[0, 100 * r[o]], np.r_[0, 100 * np.cumsum(y5[o]) / y5.sum()]


def watch20(p):
    """Table 3's yearly watch list of 1 device-year in 5 (code/p12_watch_yearly.py)."""
    flag = np.zeros(len(p), bool)
    for t in np.unique(yr5):
        ix = np.where(yr5 == t)[0]
        flag[ix[np.lexsort((TIE5[ix], -p[ix]))[:int(np.floor(0.2 * len(ix) + 0.5))]]] = True
    return 100 * flag.mean(), 100 * y5[flag].sum() / y5.sum()


with plt.rc_context(PRINT):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    yb = np.arange(len(order5))[::-1]
    for i, (key, lab) in enumerate(order5):
        ra = S5[(S5.rule == key) & (S5.outcome == "any recall")].iloc[0]
        rc = S5[(S5.rule == key) & (S5.outcome == "clinically relevant recall")].iloc[0]
        a.barh(yb[i] + 0.2, ra.flag_pct, height=0.36, color=GREY)
        a.barh(yb[i] - 0.2, ra.sensitivity_pct, height=0.36, color=BLUE)
        a.scatter([rc.sensitivity_pct], [yb[i] - 0.2], marker="D", s=14, color=ORANGE, edgecolors="white", linewidths=0.6, zorder=3)
        a.text(ra.flag_pct + 0.8, yb[i] + 0.2, f"{ra.flag_pct:.1f}%", va="center", fontsize=7)
        a.text(max(ra.sensitivity_pct, rc.sensitivity_pct) + 0.8, yb[i] - 0.2, f"{ra.sensitivity_pct:.1f}% ({rc.sensitivity_pct:.1f}%)",
               va="center", fontsize=7)
    a.set_yticks(yb); a.set_yticklabels([o[1] for o in order5])
    a.set_xlim(0, 42); a.set_xlabel("Percent")
    a.grid(False)
    a.scatter([], [], marker="s", color=GREY, label="Clearances flagged")
    a.scatter([], [], marker="s", color=BLUE, label="Five-year recalls caught")
    a.scatter([], [], marker="D", s=20, color=ORANGE, label="Clinically relevant recalls caught")  # same size as the right legend
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.3, -0.17), ncol=2, fontsize=7, handletextpad=0.2, columnspacing=1.0, labelspacing=0.3)
    for key, col, lab in [("base|gbm", GREY, "Company, class, age and year"), ("base+mde+mm|gbm", BLUE, "Adding the device's complaint reports")]:
        xs, ys = caught(Z5[key][m5])
        b.plot(xs, ys, color=col, lw=1.4, label=lab)  # straight between thresholds: a tie spread evenly over its group
        x20, y20 = watch20(Z5[key][m5])
        b.scatter([x20], [y20], s=14, color=col, zorder=3)
        b.text(x20 - 1.5 if col != GREY else x20 + 1.5, y20 + (4 if col != GREY else -6), f"{y20:.0f}%", fontsize=7.5, fontweight="bold",
               ha="right" if col != GREY else "left")
    fl = np.expm1(M5.mm_k_12m.values[m5]) >= 1
    b.scatter([100 * fl.mean()], [100 * y5[fl].sum() / y5.sum()], marker="D", s=20, color=ORANGE, edgecolors="white", linewidths=0.6,
              zorder=4, label="Any complaint report in the prior 12 months")
    b.text(100 * fl.mean() + 1.5, 100 * y5[fl].sum() / y5.sum() - 2, f"{100 * y5[fl].sum() / y5.sum():.0f}%", fontsize=7.5,
           fontweight="bold", va="top")  # the simple rule, labelled like the two model points
    b.plot([0, 100], [0, 100], color="#555555", lw=0.6, ls=(0, (3, 3)))
    b.axvline(20, color=GRID, lw=0.8)
    b.set_xlim(0, 50); b.set_ylim(0, 100)
    b.set_xlabel("Device-years watched each year (%)"); b.set_ylabel("Next-year clinically relevant\nrecalls caught (%)")
    b.grid(False)
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=7, handlelength=1.6, labelspacing=0.3)  # under the panel, level with the left legend
    fig.tight_layout(w_pad=1.5)
    save(fig, "Figure5", bbox_inches="tight", pad_inches=0.03)


# ---------------------------------------------------------------- Supplementary Fig. 1 (from the phase 2 figure 1, at print width)
classes = cls.drop("All spine").sort_values("gen_long_median").index
c1 = cls.loc[classes]
with plt.rc_context(PRINT):
    fig, ax = plt.subplots(figsize=(7, 2.9))
    yc = range(len(classes))
    ax.hlines(yc, c1.gen_long_q1, c1.gen_long_q3, color=BLUE, lw=1.4, alpha=0.45)
    ax.plot(c1.gen_long_median, yc, "o", color=BLUE, ms=5, mec="white", mew=1)
    for i, (med, nn) in enumerate(zip(c1.gen_long_median, c1.clearances)):
        ax.text(c1.gen_long_q3.iloc[i] + 0.6, i, f"{med:.0f}  (n={nn:,.0f})", va="center", fontsize=7.5)
    ax.set_yticks(list(yc), classes)
    ax.set_xlabel("Generations back to a root, longest path (median and IQR)")
    ax.set_xlim(right=c1.gen_long_q3.max() + 7)  # room for the label beside the widest interval
    ax.grid(False)
    fig.tight_layout()
    save(fig, "SupplementaryFig1", bbox_inches="tight", pad_inches=0.03)


# ---------------------------------------------------------------- Supplementary Fig. 2 (from data/results/p6_speccurve.csv, at print width)
SC = pd.read_csv(OUT / "p6_speccurve.csv")
COL2 = {"any recalled predicate (Phase 3)": GREY, "design recall": ORANGE, "strict design recall": "#b8412a",
        "confirmed design recall": "#8a2d17", "recalled in years 0-5 (landmark)": GREEN}  # as code/p6_speccurve.py
SHOW2 = {"any recalled predicate (Phase 3)": "Any recalled predicate (single indicator)", "design recall": "Design recall",
         "strict design recall": "Design root-cause codes alone", "confirmed design recall": "Recall text confirms a design fault",
         "recalled in years 0-5 (landmark)": "Predicate recalled in years 0-5 (landmark)"}
F2 = SC[SC.exposure.isin(list(COL2))].sort_values("hr").reset_index(drop=True)  # the estimates and order of code/p6_speccurve.py
with plt.rc_context(PRINT):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 4.6), gridspec_kw={"height_ratios": [3, 1.7]}, sharex=True)
    for i, r in F2.iterrows():
        ax.vlines(i, r.lo90, r.hi90, color=COL2[r.exposure], lw=1.4, alpha=0.55)
        ax.scatter([i], [r.hr], s=14, color=COL2[r.exposure], edgecolors="white", linewidths=0.6, zorder=3)
    ax.axhline(1, color="#555555", lw=0.7)
    ax.set_yscale("log"); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.5, 1, 2, 4]); ax.set_yticklabels(["0.5", "1", "2", "4"])
    ax.set_ylabel("Hazard ratio (90% interval)")
    ax.grid(False)
    for lab, col in COL2.items():
        ax.scatter([], [], color=col, s=14, label=SHOW2[lab])
    ax.legend(frameon=False, fontsize=7, loc="upper left", labelspacing=0.3, handletextpad=0.2)
    feats = [("All first recalls", F2.outcome.eq("y_any")), ("Separate recalls only", F2.outcome.eq("y_nonjoint")),
             ("Design or labeling outcome", F2.outcome.isin(["y_design", "y_label"])), ("Shrinkage prior", F2.prior.eq("default")),
             ("Held-out fit (before 2020)", F2.split.eq("train")), ("Full adjustment + family effect", F2.phase.eq("p6")),
             ("Landmark (after year 5 only)", F2.fit.str.contains("landmark"))]
    for j, (lab, mk) in enumerate(feats):
        ax2.scatter(np.where(mk)[0], [j] * int(mk.sum()), s=7, color="black", marker="s")
        ax2.scatter(np.where(~mk)[0], [j] * int((~mk).sum()), s=7, color=GRID, marker="s")
    ax2.set_yticks(range(len(feats)), [x[0] for x in feats]); ax2.set_ylim(-0.7, len(feats) - 0.3)
    ax2.set_xticks([]); ax2.spines["left"].set_visible(False); ax2.spines["bottom"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("Every fitted specification, sorted by estimate")
    fig.tight_layout(h_pad=0.6)
    save(fig, "SupplementaryFig2", bbox_inches="tight", pad_inches=0.03)


# ---------------------------------------------------------------- Supplementary Fig. 3 (from the phase 9 rolling-origin results, at print width)
R3 = pd.concat([pd.read_csv(OUT / "p9_rolling_y_any.csv"), pd.read_csv(OUT / "p9_rolling_y_any_mm.csv")])
R3 = R3.drop_duplicates(["subset", "model", "set"])
fams = [("base+lin", "Predicate lineage"), ("base+fam", "Family and product-code recalls"), ("base+des", "Design flags and test standards"),
        ("base+txt", "Summary text"), ("base+rev", "Review process"), ("base+evo", "Later modifications of the device"),
        ("base+cmp", "FDA inspections and 483 citations"), ("base+co", "Maker's recall record"),
        ("base+mde+mm", "Device complaint reports (MAUDE)"), ("base+mde+mm+co+cmp", "Complaints, maker's record, inspections")]
with plt.rc_context(PRINT):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6), sharey=True)
    for ax, sub in zip(axes, ["2013-2025", "2020-2025"]):  # left and right panels, as the legend says
        for j, (key, lab) in enumerate(fams):
            for off, mdl, col in [(0.14, "logit", GREY), (-0.14, "gbm", BLUE)]:
                r = R3[(R3.subset == sub) & (R3.model == mdl) & (R3.set == key)]
                if not len(r):
                    continue
                r = r.iloc[0]; yv = len(fams) - 1 - j + off
                ax.hlines(yv, r.dauc_lo, r.dauc_hi, color=col, lw=1.4, alpha=0.6)
                ax.scatter([r.dauc], [yv], s=12, color=col, zorder=3)
        ax.axvline(0, color="#555555", lw=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Change in held-out AUC\nagainst the base model")
        ax.grid(False)
    axes[0].set_yticks(range(len(fams))); axes[0].set_yticklabels([f[1] for f in fams][::-1])
    axes[1].tick_params(axis="y", length=0)
    axes[1].scatter([], [], s=12, color=GREY, label="Logistic regression"); axes[1].scatter([], [], s=12, color=BLUE, label="Boosted trees")
    fig.tight_layout(w_pad=1.2, rect=(0, 0.06, 1, 1))
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="lower center", bbox_to_anchor=(0.6, 0), ncol=2, fontsize=7,
               handletextpad=0.2, columnspacing=1.5)  # under both panels: inside, it meets the intervals
    save(fig, "SupplementaryFig3", bbox_inches="tight", pad_inches=0.03)


# ---------------------------------------------------------------- Table 3
bt = pd.read_csv(OUT / "p9_bootstrap.csv").set_index(["rule", "outcome", "measure"])
sc = pd.read_csv(OUT / "p9_screens.csv")
A = [("Predicate with a design recall (FDA draft guidance)", "FDA draft rule (design recall)", "FDA draft rule: predicate with a design recall"),
     ("Predicate with any recall", "Any prior predicate recall", "Any predicate recall before clearance"),
     ("Maker's recall record, same number flagged as the FDA rule", "Maker's recall record", "Maker's recall record, same number flagged as the FDA rule"),
     ("FDA rule or maker's recall record", "FDA rule or maker's recall record", "FDA rule or maker's recall record")]


def ci(rule, outcome, m, d=1):
    r = bt.loc[(rule, outcome, m)]
    return f"{r.lo95:.{d}f}-{r.hi95:.{d}f}"


out = []
for lab, brule, srule in A:
    s_all = sc[(sc.outcome == "any recall") & (sc.rule == srule)].iloc[0]
    s_cl = sc[(sc.outcome == "clinically relevant recall") & (sc.rule == srule)].iloc[0]
    out.append({"panel": "At clearance", "screen": lab, "flagged": f"{int(s_all.flagged)} ({100 * s_all.flagged / s_all.clearances:.1f}%)",
                "recalls_caught": f"{int(s_all.recalls_flagged)} ({s_all.sensitivity_pct:.1f}%; {ci(brule, 'any recall', 'sensitivity_pct')})",
                "clin_caught": f"{int(s_cl.recalls_flagged)} ({s_cl.sensitivity_pct:.1f}%; {ci(brule, 'clinically relevant recall', 'sensitivity_pct')})",
                "risk_ratio": f"{s_all.risk_ratio:.2f} ({ci(brule, 'any recall', 'risk_ratio', 2)})"})
pd.DataFrame(out).to_csv(OUT / "p10_table3_at_clearance.csv", index=False)
print(pd.DataFrame(out).to_string())
