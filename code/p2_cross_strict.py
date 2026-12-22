"""Phase 2: conservative cross-company share. A link is cross-company only when the Sept 2026 corporate parents differ
AND the applicant names at the time share no distinctive word (removes divestiture artifacts such as Stryker/VB Spine).
Output: data/results/p2_cross_company_strict.csv (by class) and data/results/p2_cross_company_strict_by_k.csv (per clearance)."""
import re
from pathlib import Path
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
STOP = {'inc', 'llc', 'ltd', 'corp', 'corporation', 'co', 'the', 'medical', 'usa', 'spine', 'spinal', 'orthopedics',
        'orthopaedics', 'international', 'group', 'company', 'technologies', 'systems', 'surgical', 'sa', 'gmbh', 'limited'}


def core(a):
    return {w for w in re.findall(r'[a-z0-9]+', str(a).lower()) if w not in STOP and len(w) > 2}


e = pd.read_csv(ROOT / 'data/derived/graph_edges.csv')
n = pd.read_csv(ROOT / 'data/derived/graph_nodes.csv').set_index('number')
ref = pd.read_csv(ROOT / 'data/derived/k510_reference_20260923.csv', dtype=str).set_index('k_number')
c = pd.read_csv(ROOT / 'data/results/clearance_features_20260925.csv')
L = c[c.has_pdf & (c.n_pred > 0)].set_index('k_number')
e = e[e.subject.isin(L.index)].copy()
e['s_app'] = e.subject.map(ref.applicant)
e['p_app'] = e.number.map(ref.applicant).fillna(e.number.map(n.applicant))
e['s_par'], e['p_par'] = e.subject.map(L.parent), e.number.map(n.parent)
e['cross_strict'] = (e.s_par != e.p_par) & e.p_par.notna() & e.apply(lambda r: not (core(r.s_app) & core(r.p_app)), axis=1)
L['cross_company_strict'] = e.groupby('subject').cross_strict.any()
L[['cross_company_strict']].to_csv(ROOT / 'data/results/p2_cross_company_strict_by_k.csv')
rows = []
for k, g in list(L.groupby('cls')) + [('All spine', L)]:
    s = g.cross_company_strict.dropna().astype(bool)
    a, m = int(s.sum()), len(s)
    rows.append(dict(cls=k, cross_any_pct=round(100 * g.cross_company_any.mean(), 1), cross_strict_pct=round(100 * a / m, 1),
                     lo90=round(100 * beta.ppf(.05, a + .5, m - a + .5), 1), hi90=round(100 * beta.ppf(.95, a + .5, m - a + .5), 1)))
d = pd.DataFrame(rows)
d.to_csv(ROOT / 'data/results/p2_cross_company_strict.csv', index=False)
print(d.to_string(index=False))
