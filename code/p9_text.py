"""Phase 9: text features from the 510(k) summaries.

txt_score   a text risk score: L2 logistic regression on TF-IDF of each summary (words and word pairs), trained on the
            training period only. Label: a first recall during the device's pre-2020 follow-up; log years of pre-2020
            follow-up enters as a feature. Clearances with pre-2020 follow-up get out-of-fold scores (5 folds grouped by
            lineage family); clearances decided 2020 or later get the score from the model fit on all training devices.
txt_novelty 1 - the largest cosine similarity between the summary and the summaries of its direct predicates (how much
            the text departs from what it claims equivalence to); NaN when no predicate summary is on file.
txt_len     log characters of the summary.
Also writes the top-weighted terms (for interpretation) to data/results/p9_text_terms.csv.
Output: data/derived/p9_text.csv (one row per clearance)
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack, csr_matrix

ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data/derived/p6_panel.csv", parse_dates=["start"])
E = pd.read_csv(ROOT / "data/derived/graph_edges.csv")
T = ROOT / "data/derived/text"

K = P.k_number.unique()
tr = P[P.calyear < 2020].groupby("k_number").agg(y=("y_any", "max"), yrs=("exposure", "sum"))
fam = P.drop_duplicates("k_number").set_index("k_number").family

def read(k):
    p = T / f"{k}.txt"
    return p.read_text(errors="ignore") if p.exists() else ""
need = set(K) | set(E[E.subject.isin(K)].number)
raw = {k: read(k) for k in need}
# drop template lines: a normalised line found in 20 or more summaries is FDA letter or form boilerplate
normline = lambda l: re.sub(r"[^a-z ]+", " ", l.lower()).split()
from collections import Counter
dfc = Counter()
for t in raw.values():
    dfc.update({" ".join(normline(l)) for l in t.splitlines() if len(normline(l)) >= 2})
TEMPLATE = {l for l, c in dfc.items() if c >= 20}
text = {k: "\n".join(l for l in t.splitlines() if " ".join(normline(l)) not in TEMPLATE) for k, t in raw.items()}
print("template lines dropped:", len(TEMPLATE), "chars kept:", round(sum(map(len, text.values())) / max(1, sum(map(len, raw.values()))), 3))
docs = pd.Series({k: text[k] for k in K})
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
# stop words include tokens from FDA letter headers and signature blocks
STOPW = list(ENGLISH_STOP_WORDS | {"adulteration", "cdrh", "ode", "division", "boulevard", "sincerely", "director", "enclosure",
    "letter", "act", "federal", "subpart", "establishment", "www", "fda", "gov", "page", "tim", "kim", "eli", "iru", "jun",
    "rockville", "hhs", "http", "https", "cfr", "evaluation", "submitter", "llc", "inc", "company", "regulation", "office",
    "center", "devices", "radiological", "health", "acting", "branch", "chief", "deputy", "phone", "fax", "email", "mail"})
vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-z][a-z]{2,}\b", ngram_range=(1, 2), min_df=10, max_df=0.4, stop_words=STOPW,
                      sublinear_tf=True, max_features=30000)
vec.fit(docs[docs.str.len() > 200])
Xall = vec.transform(docs.values)

def design(idx):
    yrs = np.log(tr.yrs.reindex(idx).fillna(0.1).clip(lower=0.1).values)[:, None]
    return hstack([Xall[[docs.index.get_loc(k) for k in idx]], csr_matrix(yrs)]).tocsr()

C = 0.5
trk = tr.index[tr.index.isin(docs.index)]
score = pd.Series(np.nan, index=K)
gkf = GroupKFold(n_splits=5)
for a, b in gkf.split(trk, groups=fam.reindex(trk).values):
    m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(design(trk[a]), tr.y.reindex(trk[a]).values)
    Xb = design(trk[b]); Xb[:, -1] = 0.0  # score at a common follow-up so the score ranks text, not exposure
    score[trk[b]] = m.decision_function(Xb)
m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(design(trk), tr.y.reindex(trk).values)
new = [k for k in K if k not in set(trk)]
Xn = design(new); Xn[:, -1] = 0.0
score[new] = m.decision_function(Xn)
from sklearn.metrics import roc_auc_score
print("text-only OOF AUC on training devices (pre-2020 recall):", round(roc_auc_score(tr.y.reindex(trk), score[trk]), 3), "n", len(trk), "events", int(tr.y.sum()))

terms = np.array(vec.get_feature_names_out())
w = m.coef_[0][:-1]
o = np.argsort(w)
pd.DataFrame({"term": list(terms[o[-40:]][::-1]) + list(terms[o[:40]]), "weight": list(w[o[-40:]][::-1]) + list(w[o[:40]]),
              "direction": ["risk"] * 40 + ["protective"] * 40}).to_csv(ROOT / "data/results/p9_text_terms.csv", index=False)

# novelty against direct predicates
pv = pd.Series({k: text[k] for k in need})
ok = pv[pv.str.len() > 200]
V = vec.transform(ok.values); pos = {k: i for i, k in enumerate(ok.index)}
preds = E[E.subject.isin(K)].groupby("subject").number.apply(set)
nov = {}
for k in K:
    if k not in pos: continue
    ps = [pos[p] for p in preds.get(k, set()) if p in pos and p != k]
    if ps:
        nov[k] = 1 - float((V[ps] @ V[pos[k]].T).toarray().max())
out = pd.DataFrame({"k_number": K, "txt_score": score.reindex(K).values, "txt_novelty": pd.Series(nov).reindex(K).values,
                    "txt_len": np.log1p(docs.str.len().reindex(K).values)})
out.to_csv(ROOT / "data/derived/p9_text.csv", index=False)
print(out.describe().round(3).to_string())
print(pd.read_csv(ROOT / "data/results/p9_text_terms.csv").groupby("direction").term.apply(lambda s: ", ".join(s[:20])).to_string())
