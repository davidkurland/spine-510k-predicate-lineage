"""Phase 6: specification curve and E-values for the recalled-predicate effect.

Specification curve: every fitted estimate of a "predicate recalled before clearance" effect across Phases 3, 5 and 6
(exposure definition x outcome x prior x adjustment set x family effect), sorted by size, with 90% intervals, so a reader
sees every analytic choice and its estimate rather than one chosen fit.
E-values (VanderWeele and Ding 2017): the minimum strength of association, on the risk-ratio scale, that an unmeasured
confounder would need with both exposure and outcome to explain away the estimate (point) or move its interval to 1
(the 90% lower bound). With a rare outcome the hazard ratio approximates the risk ratio.
Outputs: data/results/p6_speccurve.csv, data/results/fig_spec_curve.png, data/results/p6_evalues.csv"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "data/results"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"any recalled predicate (Phase 3)": "#a9a8a3", "design recall": "#eb6834", "strict design recall": "#b8412a", "confirmed design recall": "#8a2d17",
       "other prior recall": "#2a78d6", "recalled only after": "#6b6a66", "recalled in years 0-5 (landmark)": "#1baf7a"}
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})
EXPO = {"pred_recalled_before": "any recalled predicate (Phase 3)", "rec_before_design": "design recall",
        "rec_before_design_strict": "strict design recall", "rec_before_design_verified": "confirmed design recall", "rec_before_other": "other prior recall",
        "rec_before_nonstrict": "other prior recall", "rec_after_only": "recalled only after",
        "lm_pred_recall_0_5": "recalled in years 0-5 (landmark)"}
rows = []
for p in sorted(O.glob("p[356]_*.json")):
    name = p.stem
    if not any(name.startswith(s) for s in ("p3_lineage_", "p5_y_", "p6_")) or name.startswith("p6_p9_"):
        continue  # the p6_p9_* refits feed the prediction check, not the specification curve
    r = json.load(open(p))
    if "hazard_ratios" not in r or not r.get("diagnostics", {}).get("pass", False):
        continue
    phase = name[:2]
    outcome = r.get("outcome", name.split("_")[2] if phase == "p3" else "")
    adj = {"p3": "Phase 3 covariates", "p5": "Phase 3 covariates", "p6": "+ popularity, catalog, recall habit, family effect"}[phase]
    for cov, lab in EXPO.items():
        if cov in r["hazard_ratios"]:
            h = r["hazard_ratios"][cov]
            rows.append(dict(fit=name, phase=phase, exposure=lab, outcome=outcome, prior=r.get("prior"), split=r.get("split"),
                             adjustment=adj, hr=h["hr_unit_median"], lo90=h["hr_unit_90"][0], hi90=h["hr_unit_90"][1]))
S = pd.DataFrame(rows)
S = S[~((S.exposure == "other prior recall") & (S.phase == "p6") & S.fit.str.contains("strict"))]  # keep one 'other' per fit
S.to_csv(O / "p6_speccurve.csv", index=False)

# figure: design-type exposures only (the claim under test), plus the Phase 3 any-recall estimates for contrast
F = S[S.exposure.isin(["any recalled predicate (Phase 3)", "design recall", "strict design recall", "confirmed design recall", "recalled in years 0-5 (landmark)"])]
F = F.sort_values("hr").reset_index(drop=True)
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.2), gridspec_kw={"height_ratios": [3, 1.6]}, sharex=True)
for i, r in F.iterrows():
    c = COL[r.exposure]
    ax.vlines(i, r.lo90, r.hi90, color=c, lw=2, alpha=0.55)
    ax.scatter([i], [r.hr], s=30, color=c, edgecolors=SURF, linewidths=1, zorder=3)
ax.axhline(1, color=INK2, lw=1)
ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 4]); ax.set_yticklabels(["0.5", "1", "2", "4"])
from matplotlib.ticker import NullFormatter, NullLocator
ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylabel("Hazard ratio (90% interval)")
ax.grid(axis="y", color=GRID, lw=0.6)
SHOW = {"any recalled predicate (Phase 3)": "Any recalled predicate (single indicator)", "design recall": "Design recall",
        "strict design recall": "Design root-cause codes alone", "confirmed design recall": "Recall text confirms a design fault",
        "recalled in years 0-5 (landmark)": "Predicate recalled in years 0-5 (landmark)"}  # legend wording; the data keep their labels
for lab, c in COL.items():
    if lab in set(F.exposure):
        ax.scatter([], [], color=c, s=30, label=SHOW.get(lab, lab))
ax.legend(frameon=False, fontsize=8, loc="upper left")
feats = [("All first recalls", F.outcome.eq("y_any")), ("Separate recalls only", F.outcome.eq("y_nonjoint")),
         ("Design or labeling outcome", F.outcome.isin(["y_design", "y_label"])), ("Shrinkage prior", F.prior.eq("default")),
         ("Held-out fit (before 2020)", F.split.eq("train")), ("Full adjustment + family effect", F.phase.eq("p6")), ("Landmark (after year 5 only)", F.fit.str.contains("landmark"))]
for j, (lab, m) in enumerate(feats):
    ax2.scatter(np.where(m)[0], [j] * int(m.sum()), s=14, color=INK, marker="s")
    ax2.scatter(np.where(~m)[0], [j] * int((~m).sum()), s=14, color=GRID, marker="s")
ax2.set_yticks(range(len(feats)), [x[0] for x in feats]); ax2.set_ylim(-0.7, len(feats) - 0.3)
ax2.set_xticks([]); ax2.spines["left"].set_visible(False); ax2.spines["bottom"].set_visible(False)
ax2.set_xlabel("Every fitted specification, sorted by estimate")
fig.suptitle("The design-recall estimate across every fitted specification", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
D = F[F.exposure.isin(["design recall", "strict design recall", "confirmed design recall"]) & ~F.fit.str.contains("landmark")]
fig.text(0.01, 0.945, f"{len(F)} specifications that passed diagnostics. Design-recall estimates over the whole follow-up: lower 90% bound above 1\n"
         f"in {int((D.lo90 > 1).sum())} of {len(D)}. The landmark fits (after year 5 only) show no excess.", fontsize=8.5, color=INK2, va="top")
json.dump({"spec_total": len(F), "spec_design": len(D), "spec_design_lo_gt1": int((D.lo90 > 1).sum())}, open(O / "p6_spec_facts.json", "w"))
fig.tight_layout(rect=(0, 0, 1, 0.89))
fig.subplots_adjust(top=0.875)  # tight_layout leaves a gap under the two-line subtitle
fig.savefig(O / "fig_spec_curve.png", dpi=200)

# E-values
def ev(rr):
    rr = max(rr, 1 / rr) if rr > 0 else np.nan
    return rr + np.sqrt(rr * (rr - 1)) if rr > 1 else 1.0
key = [("p6_adj_y_any_normal_full", "rec_before_design"), ("p6_adj_y_nonjoint_normal_full", "rec_before_design"),
       ("p6_adj_y_any_default_full", "rec_before_design"), ("p6_strict_y_any_normal_full", "rec_before_design_strict"),
       ("p5_y_any_normal_full", "rec_before_design"), ("p6_adj_y_any_normal_full", "rec_after_only"),
       ("p6_verified_y_any_normal_full", "rec_before_design_verified"), ("p6_verified_y_nonjoint_normal_full", "rec_before_design_verified"), ("p6_adj_y_nonjoint_default_full", "rec_before_design"), ("p6_landmark_y_any_normal_full", "lm_pred_recall_0_5")]
E = []
for fit, cov in key:
    m = S[(S.fit == fit) & (S.exposure == EXPO[cov])]
    if len(m):
        r = m.iloc[0]
        E.append(dict(fit=fit, exposure=r.exposure, hr=r.hr, lo90=r.lo90, e_point=round(ev(r.hr), 2), e_lower=round(ev(r.lo90) if r.lo90 > 1 else 1.0, 2)))
pd.DataFrame(E).to_csv(O / "p6_evalues.csv", index=False)
print(len(S), "estimates;", len(F), "in figure"); print(pd.DataFrame(E).to_string(index=False))
