"""Data understanding and preparation for the thesis (no model training).
Run from the folder that contains the CSV files:  python thesis_data_preparation.py
Needs: pip install pandas numpy matplotlib
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(".")          # folder with the CSV files
OUT = Path("prepared")
OUT.mkdir(exist_ok=True)
RATES = ["01pct", "02pct", "05pct", "10pct"]
NUM = ["delta_t_s", "latency_ms", "records_accessed", "data_kb",
       "tokens_in", "tokens_out", "approval_latency_s"]
MAX_LEN, STRIDE = 64, 32

fdict = pd.read_csv(DATA / "feature_dictionary.csv")
FEATURES = fdict.loc[fdict.role == "feature", "column"].tolist()
vocab_df = pd.read_csv(DATA / "event_vocabulary.csv", keep_default_na=False)
VOCAB = dict(zip(vocab_df.token, vocab_df.token_id))


def windows(events):
    """Turn each session into fixed-length windows of token ids and numeric channels."""
    events = events.sort_values(["session_id", "step_no"]).copy()
    events["token_id"] = events.event_token.map(VOCAB).fillna(VOCAB["<UNK>"]).astype(int)
    num = np.log1p(events[NUM].fillna(0).clip(lower=0))
    num["is_external"] = (events.destination == "external").astype(int)
    num["is_error"] = events.status.isin(["error", "timeout"]).astype(int)
    num["is_denied"] = (events.status == "denied").astype(int)
    num["is_self_approval"] = ((events.event_type == "approval_decision")
                               & (events.approver_id == events.user_id)).astype(int)
    tok, val, sid = [], [], []
    for session, idx in events.groupby("session_id", sort=False).indices.items():
        t = events.token_id.to_numpy()[idx]
        v = num.to_numpy(dtype=np.float32)[idx]
        last = max(len(t) - MAX_LEN, 0)
        for start in range(0, last + STRIDE if last else 1, STRIDE):
            part_t, part_v = t[start:start + MAX_LEN], v[start:start + MAX_LEN]
            pad = MAX_LEN - len(part_t)
            tok.append(np.pad(part_t, (0, pad)))
            val.append(np.pad(part_v, ((0, pad), (0, 0))))
            sid.append(session)
    return np.array(tok), np.array(val), np.array(sid)


summary = []
for rate in RATES:
    ev = pd.read_csv(DATA / f"events_rate_{rate}.csv", low_memory=False)
    ss = pd.read_csv(DATA / f"sessions_rate_{rate}.csv", low_memory=False)

    # Quality checks
    assert not ev.event_id.duplicated().any(), "duplicate event_id"
    assert not ss.session_id.duplicated().any(), "duplicate session_id"
    assert set(ev.session_id) == set(ss.session_id), "sessions do not match"
    assert ss[FEATURES].isna().sum().sum() == 0, "missing feature values"
    assert ss.loc[ss.split == "train", "is_anomalous_session"].sum() == 0, "anomaly in training"
    order = ev.sort_values(["session_id", "step_no"])
    times = pd.to_datetime(order.timestamp, format="ISO8601")
    backwards = (times.groupby(order.session_id).diff().dt.total_seconds() < 0).sum()

    for split in ["train", "validation", "test"]:
        s = ss[ss.split == split]
        if split == "train":
            s = s[s.baseline_ready == 1]          # drop warm-up sessions
        e = ev[ev.split == split]
        s[["session_id", "user_id"] + FEATURES].to_csv(OUT / f"X_{split}_{rate}.csv", index=False)
        s[["session_id", "is_anomalous_session", "anomaly_type"]].to_csv(
            OUT / f"labels_{split}_{rate}.csv", index=False)
        tok, val, sid = windows(e)
        np.savez_compressed(OUT / f"seq_{split}_{rate}.npz", tokens=tok, values=val, session_id=sid)
        summary.append(dict(rate=rate, split=split, events=len(e), sessions_all=e.session_id.nunique(),
                            feature_rows=len(s), anomalous=int(s.is_anomalous_session.sum()),
                            sequence_windows=len(tok), time_order_errors=int(backwards)))

summary = pd.DataFrame(summary)
summary.to_csv(OUT / "preparation_summary.csv", index=False)
print(summary.to_string(index=False))

# Data understanding (10% version)
ev = pd.read_csv(DATA / "events_rate_10pct.csv", low_memory=False)
ss = pd.read_csv(DATA / "sessions_rate_10pct.csv", low_memory=False)
users, tools = pd.read_csv(DATA / "users.csv"), pd.read_csv(DATA / "tools.csv")
per_session = ev.groupby("session_id").size()
print("\nEvent types\n", ev.event_type.value_counts())
print("\nEvents per session\n", per_session.describe())
print("\nUsers per department\n", users.department.value_counts())
print("\nTools by risk\n", tools.risk.value_counts())
print("\nTools needing approval:", int(tools.needs_approval.sum()))


def chart(series, title, xlabel, name, kind="bar"):
    plt.figure(figsize=(8, 4.5))
    series.plot(kind=kind, **({"bins": 40} if kind == "hist" else {}))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=200)
    plt.close()


chart(ev.event_type.value_counts(), "Events by type", "Event type", "fig_event_types.png")
chart(per_session, "Events per session", "Events", "fig_events_per_session.png", "hist")
chart(pd.to_datetime(ss.start_time, format="ISO8601").dt.hour.value_counts().sort_index(),
      "Sessions by starting hour", "Hour of day", "fig_start_hour.png")
