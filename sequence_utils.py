"""
sequence_utils.py -- reference construction of LSTM input sequences from an events file (no labels are used as input).
Per event: categorical token id (event_vocabulary.csv, built from TRAINING events only) + numeric/flag channels.
Sessions are ordered by step_no. Sessions longer than max_len are split into overlapping windows (session score = max window score);
shorter sessions are right-padded and masked.
"""
import numpy as np, pandas as pd

NUM_COLS = ["delta_t_s", "latency_ms", "records_accessed", "data_kb", "tokens_in", "tokens_out", "approval_latency_s"]
FLAG_NAMES = ["is_external", "is_error", "is_denied", "approver_is_requester"]

def load_vocab(path):
    v = pd.read_csv(path, keep_default_na=False); return dict(zip(v.token, v.token_id))

def encode_events(ev, vocab):
    """Adds token_id (UNK for unseen tokens) and returns (token_ids, numeric matrix [n, len(NUM_COLS)+len(FLAG_NAMES)])."""
    ids = ev["event_token"].map(vocab).fillna(vocab["<UNK>"]).astype(int).to_numpy()
    num = np.log1p(ev[NUM_COLS].fillna(0).clip(lower=0).to_numpy(dtype=float))
    flags = np.column_stack([(ev.destination == "external"), ev.status.isin(["error", "timeout"]), ev.status == "denied",
                             (ev.event_type == "approval_decision") & (ev.approver_id == ev.user_id)]).astype(float)
    return ids, np.hstack([num, flags])

def session_sequences(ev, vocab, max_len=64, stride=32):
    ev = ev.sort_values(["session_id", "step_no"]); ids, num = encode_events(ev, vocab)
    sid = ev.session_id.to_numpy(); bounds = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1], True])
    X, N, M, S, W = [], [], [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        starts = [0] if b - a <= max_len else list(range(0, b - a - max_len + stride, stride))
        for w, s in enumerate(starts):
            seg = slice(a + s, min(a + s + max_len, b)); n = seg.stop - seg.start
            x = np.zeros(max_len, int); x[:n] = ids[seg]; y = np.zeros((max_len, num.shape[1]), np.float32); y[:n] = num[seg]
            m = np.zeros(max_len, bool); m[:n] = True; X.append(x); N.append(y); M.append(m); S.append(sid[a]); W.append(w)
    return dict(token_ids=np.array(X), numeric=np.array(N), mask=np.array(M), session_id=np.array(S), window_idx=np.array(W))
