"""
suitability_smoke_test.py -- NOT a research result. A quick probe of whether the dataset is neither trivial nor impossible.
  IF      : IsolationForest fitted on clean TRAIN sessions (baseline_ready=1), scored on validation/test.
  ZSCORE  : illustrative statistical baseline = max |per-user robust z| over a few session features (train medians/MAD).
  BIGRAM  : sequence-surprise proxy (add-k bigram LM over event tokens, trained on train sessions). Stand-in for a sequence model, not an LSTM.
Labels are used ONLY to compute metrics.
"""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from collections import Counter, defaultdict
out = sys.argv[1] if len(sys.argv) > 1 else "out"
from session_features import FEATURE_COLUMNS
Z_FEATS = ["n_events","n_tasks","n_tool_calls","n_agent_runs","total_records","total_data_kb","max_repeat_tool","n_denied_calls","duration_s","max_calls_per_run"]

def bigram_scores(ev, train_sessions):
    ev = ev.sort_values(["session_id", "step_no"]); toks = ev.groupby("session_id").event_token.apply(list)
    cnt, tot = Counter(), Counter(); V = ev.event_token.nunique() + 1
    for s in train_sessions:
        t = ["<S>"] + toks[s]
        for a, b in zip(t, t[1:]): cnt[(a, b)] += 1; tot[a] += 1
    def nll(t):
        t = ["<S>"] + t; x = [-np.log((cnt[(a, b)] + 0.1) / (tot[a] + 0.1 * 60)) for a, b in zip(t, t[1:])]; return max(x), np.mean(x)
    return toks.apply(nll)

rows = []
for tag in ["rate_01pct", "rate_02pct", "rate_05pct", "rate_10pct"]:
    S = pd.read_csv(f"{out}/sessions_{tag}.csv"); S[["anomaly_code"]] = S[["anomaly_code"]].fillna(""); ev = pd.read_csv(f"{out}/events_{tag}.csv", usecols=["session_id", "step_no", "event_token"])
    tr = S[(S.split == "train") & (S.baseline_ready == 1)]
    iso = IsolationForest(n_estimators=300, random_state=0).fit(tr[FEATURE_COLUMNS])
    S["IF"] = -iso.score_samples(S[FEATURE_COLUMNS])
    med = tr.groupby("user_id")[Z_FEATS].median(); mad = tr.groupby("user_id")[Z_FEATS].agg(lambda x: (x - x.median()).abs().median()); gmad = tr[Z_FEATS].apply(lambda x: (x - x.median()).abs().median())
    z = ((S[Z_FEATS] - S.user_id.map(lambda u: 0).values[:, None] * 0) - med.reindex(S.user_id).values).abs() / np.maximum(mad.reindex(S.user_id).values * 1.4826, np.maximum(gmad.values * 1.4826, 1e-6) * 0.5)
    S["ZSCORE"] = z.max(axis=1).values
    bg = bigram_scores(ev, tr.session_id); S["BIGRAM"] = S.session_id.map(bg.map(lambda x: x[0]))
    for sp in ["validation", "test"]:
        d = S[(S.split == sp)]; y = d.is_anomalous_session.values
        for m in ["IF", "ZSCORE", "BIGRAM"]:
            thr = np.quantile(S[(S.split == "train") & (S.baseline_ready == 1)][m], 0.99); pred = d[m] > thr
            tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); P = tp / max(pred.sum(), 1); Rc = tp / max(y.sum(), 1)
            rows.append(dict(version=tag, split=sp, model=m, anomaly_code="ALL", n_pos=int(y.sum()), prevalence=round(y.mean(), 4), pr_auc=round(average_precision_score(y, d[m]), 3),
                             precision=round(P, 3), recall=round(Rc, 3), f1=round(2 * P * Rc / max(P + Rc, 1e-9), 3), fpr=round(fp / max((y == 0).sum(), 1), 4)))
            for c in sorted(set(d.anomaly_code) - {""}):
                mk = (d.anomaly_code == c) | (y == 0); yy = (d.anomaly_code[mk] == c).values
                rows.append(dict(version=tag, split=sp, model=m, anomaly_code=c, n_pos=int(yy.sum()), prevalence=round(yy.mean(), 4), pr_auc=round(average_precision_score(yy, d[m][mk]), 3),
                                 recall=round((pred[mk] & yy).sum() / max(yy.sum(), 1), 3)))
R = pd.DataFrame(rows); R.to_csv(f"{out}/suitability_smoke_test.csv", index=False)
pd.set_option("display.width", 200)
print(R[R.anomaly_code == "ALL"].pivot_table(index=["version", "split"], columns="model", values=["pr_auc", "recall", "fpr"]).round(3))
t = R[(R.version == "rate_10pct") & (R.split == "test") & (R.anomaly_code != "ALL")].pivot_table(index="anomaly_code", columns="model", values="pr_auc").round(2)
t["n_pos"] = R[(R.version == "rate_10pct") & (R.split == "test") & (R.anomaly_code != "ALL") & (R.model == "IF")].set_index("anomaly_code").n_pos; print("\n10% test, per-type PR-AUC (type vs normal):\n", t)

# ---- signal-by-severity table: best single-feature AP (oracle gauge of presence/overlap of signal) and IF AP, 10% version, validation+test
S = pd.read_csv(f"{out}/sessions_rate_10pct.csv"); S["anomaly_code"] = S.anomaly_code.fillna(""); S["severity"] = S.severity.fillna("")
tr = S[(S.split == "train") & (S.baseline_ready == 1)]; iso = IsolationForest(n_estimators=300, random_state=0).fit(tr[FEATURE_COLUMNS]); S["IF"] = -iso.score_samples(S[FEATURE_COLUMNS])
ev = S[S.split.isin(["validation", "test"])]; norm = ev[ev.is_anomalous_session == 0]; rows = []
for c in sorted(set(ev.anomaly_code) - {""}):
    for sev in ["low", "medium", "high"]:
        a = ev[(ev.anomaly_code == c) & (ev.severity == sev)]; d = pd.concat([a, norm]); y = np.r_[np.ones(len(a)), np.zeros(len(norm))]
        best = max(((average_precision_score(y, sg * d[f].values), f) for f in FEATURE_COLUMNS for sg in (1, -1)))
        rows.append(dict(anomaly_code=c, severity=sev, n_anomalous_sessions=len(a), best_single_feature=best[1], best_single_feature_ap=round(best[0], 2),
                         isolation_forest_ap=round(average_precision_score(y, d["IF"].values), 2)))
pd.DataFrame(rows).to_csv(f"{out}/suitability_signal_by_severity.csv", index=False)
