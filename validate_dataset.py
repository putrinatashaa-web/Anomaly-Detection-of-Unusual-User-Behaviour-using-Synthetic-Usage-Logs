"""validate_dataset.py -- data-quality, leakage and scenario-definition validation for every generated version."""
import re, os
import numpy as np, pandas as pd
from synth_config import *
from session_features import build_session_table, FEATURE_COLUMNS, LABEL_COLUMNS
import sequence_utils as SQ

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\+08:00$")
REQUIRED = ["event_id","timestamp","session_id","step_no","split","user_id","actor_type","actor_id","event_type","event_token"]
class Rep:
    def __init__(self): self.rows = []
    def add(self, ver, cid, cat, desc, n, bad, detail="", info=False):
        self.rows.append(dict(version=ver, check_id=cid, category=cat, description=desc, n_checked=int(n), n_violations=int(bad),
                              status="INFO" if info else ("PASS" if bad == 0 else "FAIL"), detail=detail))

def _t(ev): return pd.to_datetime(ev.timestamp.str.slice(0, 23))

def validate_version(R, tag, ev, sess, inst, rate, users, n_norm, checkpoints):
    v = tag; ev = ev.copy(); ev["ts"] = _t(ev); ids_user = set(users.user_id); mgrs = set(users.user_id[users.role == "manager"])
    # ---- structure & types
    exp_cols = set(["event_id","timestamp","session_id","step_no","split","user_id","actor_type","actor_id","agent_id","task_id","run_id","parent_request_id","event_type","event_token","task_type","tool_name","tool_risk","action_type","approval_required","approval_id","approval_decision","approver_id","approval_latency_s","destination","records_accessed","data_kb","latency_ms","status","tokens_in","tokens_out","delta_t_s","is_anomaly","anomaly_type","anomaly_instance_id"])
    cols = set(ev.columns) - {"ts"}; bad = len(exp_cols - cols) + len(cols - exp_cols); R.add(v, "S01", "schema", "events columns exactly match the documented schema", len(exp_cols), bad)
    num_ok = all(pd.api.types.is_numeric_dtype(ev[c]) for c in ["step_no","approval_required","approval_latency_s","records_accessed","data_kb","latency_ms","tokens_in","tokens_out","delta_t_s","is_anomaly"])
    str_ok = all(ev[c].map(lambda x: isinstance(x, str)).all() for c in ["event_id","session_id","user_id","actor_type","event_type","anomaly_type"])
    R.add(v, "S02", "types", "numeric columns numeric, identifier/categorical columns string", 2, int(not num_ok) + int(not str_ok))
    miss = int(sum((ev[c].isna() | (ev[c] == "")).sum() for c in REQUIRED)); R.add(v, "S03", "missing", "no missing values in always-required fields", len(ev) * len(REQUIRED), miss)
    cond = {"tool_call": ["tool_name","tool_risk","status","latency_ms","records_accessed","data_kb","tokens_in","agent_id","run_id","task_id","parent_request_id"],
            "approval_request": ["tool_name","approval_id","agent_id","run_id"], "approval_decision": ["tool_name","approval_id","approval_decision","approver_id","approval_latency_s","run_id"],
            "task_submit": ["task_id","task_type","agent_id"], "agent_start": ["agent_id","task_id","run_id","parent_request_id"]}
    bad = n = 0
    for et, cols in cond.items():
        d = ev[ev.event_type == et]; n += len(d) * len(cols); bad += int(sum((d[c].isna() | (d[c] == "")).sum() for c in cols))
    R.add(v, "S04", "missing", "event-type-specific required fields are populated", n, bad)
    R.add(v, "S05", "duplicates", "duplicate event_id", len(ev), int(ev.event_id.duplicated().sum()))
    R.add(v, "S06", "duplicates", "duplicate (session_id, step_no)", len(ev), int(ev.duplicated(["session_id", "step_no"]).sum()))
    # ---- timestamps & ordering
    badfmt = int((~ev.timestamp.map(lambda x: bool(TS_RE.match(x)))).sum()); R.add(v, "T01", "timestamp", "timestamp format ISO-8601 with ms and +08:00 offset", len(ev), badfmt)
    lo, hi = pd.Timestamp(START), pd.Timestamp(START) + pd.Timedelta(days=N_DAYS + 1)
    R.add(v, "T02", "timestamp", "timestamps within the simulation window", len(ev), int(((ev.ts < lo) | (ev.ts >= hi)).sum()))
    e2 = ev.sort_values(["session_id", "step_no"]); dt = e2.groupby("session_id").ts.diff().dt.total_seconds()
    R.add(v, "T03", "order", "within-session timestamps strictly increasing in step_no order", int(dt.notna().sum()), int((dt <= 0).sum()))
    cnt = e2.groupby("session_id").step_no.agg(["min", "max", "size"]); R.add(v, "T04", "order", "step_no is exactly 1..n in each session", len(cnt), int(((cnt["min"] != 1) | (cnt["max"] != cnt["size"])).sum()))
    R.add(v, "T05", "order", "events file globally sorted by timestamp", len(ev), int((ev.ts.diff().dt.total_seconds() < 0).sum()))
    fl = e2.groupby("session_id").event_type.agg(["first", "last"]); ns = e2[e2.event_type == "session_start"].groupby("session_id").size(); ne = e2[e2.event_type == "session_end"].groupby("session_id").size()
    R.add(v, "T06", "sequence", "each session starts with exactly one session_start and ends with exactly one session_end", len(fl), int(((fl["first"] != "session_start") | (fl["last"] != "session_end") | (ns != 1) | (ne != 1)).sum()))
    dd = (e2.delta_t_s - dt.fillna(0)).abs(); R.add(v, "T07", "consistency", "delta_t_s equals the timestamp difference to the previous event", len(ev), int((dd > 0.0011).sum()))
    # ---- references & attribution
    sess_user = ev.groupby("session_id").user_id.nunique(); sess_split = ev.groupby("session_id").split.nunique()
    R.add(v, "R01", "reference", "user_id exists in users.csv; each session has exactly one user", len(ev), int((~ev.user_id.isin(ids_user)).sum() + (sess_user != 1).sum()))
    ag = ev[ev.agent_id != ""]; R.add(v, "R02", "reference", "agent_id exists in agents", len(ag), int((~ag.agent_id.isin(AGENTS)).sum()))
    tc = ev[ev.event_type == "tool_call"]; R.add(v, "R03", "reference", "tool_name exists in tools", len(tc), int((~tc.tool_name.isin(TOOLS)).sum()))
    tk = ev[ev.task_id != ""].groupby("task_id").agg(s=("session_id", "nunique"), u=("user_id", "nunique"), a=("agent_id", "nunique"))
    R.add(v, "R04", "reference", "each task_id belongs to one session, one user and one agent", len(tk), int(((tk.s != 1) | (tk.u != 1) | (tk.a != 1)).sum()))
    rn = ev[ev.run_id != ""].groupby("run_id").agg(t=("task_id", "nunique"), a=("agent_id", "nunique")); R.add(v, "R05", "reference", "each run_id belongs to one task and one agent", len(rn), int(((rn.t != 1) | (rn.a != 1)).sum()))
    ts_ev = ev[ev.event_type == "task_submit"].set_index("event_id"); child = ev[ev.parent_request_id != ""]
    j = child.join(ts_ev[["session_id", "task_id"]].rename(columns={"session_id": "ps", "task_id": "pt"}), on="parent_request_id")
    R.add(v, "R06", "reference", "parent_request_id points to the task_submit of the same session and task", len(child), int((j.ps != j.session_id).sum() + (j.pt != j.task_id).sum() + (child.parent_request_id.isin(ts_ev.index) == False).sum()))
    R.add(v, "R07", "reference", "every task-scoped event has a parent_request_id", int((ev.task_id != "").sum() - (ev.event_type == "task_submit").sum()), int(((ev.task_id != "") & (ev.event_type != "task_submit") & (ev.parent_request_id == "")).sum()))
    ua = ev.event_type.isin(["session_start", "task_submit", "session_end"]); aa = ev.event_type.isin(["agent_start", "tool_call", "approval_request"]); da = ev.event_type == "approval_decision"
    bad = int((ua & ((ev.actor_type != "user") | (ev.actor_id != ev.user_id))).sum() + (aa & ((ev.actor_type != "agent") | (ev.actor_id != ev.agent_id))).sum() +
              (da & ((ev.actor_type != "approver") | (ev.actor_id != ev.approver_id) | (~ev.actor_id.isin(ids_user)))).sum())
    R.add(v, "R08", "attribution", "actor_type/actor_id match the event type (user / agent / approver) and are valid ids", len(ev), bad)
    R.add(v, "R09", "attribution", "agent events never attributed to a human (actor_id of agent events is an agent id)", int(aa.sum()), int((aa & ~ev.actor_id.isin(AGENTS)).sum()))
    R.add(v, "R10", "reference", "sessions table: same session ids, one split per session, session count matches events", len(sess), int(set(sess.session_id) != set(ev.session_id)) + int((sess_split != 1).sum()))
    # ---- approvals
    rq = ev[ev.event_type == "approval_request"].set_index("approval_id"); dc = ev[ev.event_type == "approval_decision"].set_index("approval_id")
    R.add(v, "P01", "approval", "every approval_id has exactly one request and one decision", len(rq), int(set(rq.index) != set(dc.index)) + int(rq.index.duplicated().sum() + dc.index.duplicated().sum()))
    m = rq.join(dc, rsuffix="_d", how="inner")
    bad = int((m.step_no_d != m.step_no + 1).sum() + (m.tool_name != m.tool_name_d).sum() + (m.run_id != m.run_id_d).sum() + ((m.ts_d - m.ts).dt.total_seconds() - m.approval_latency_s_d).abs().gt(0.0011).sum())
    R.add(v, "P02", "approval", "decision directly follows its request (same tool, run; latency equals timestamp difference)", len(m), bad)
    lab_self = m.is_anomaly_d == 1
    own_mgr = m.agent_id.map(AGENT_OWNER)
    ok_mgr = [(a in mgrs and users.set_index("user_id").department[a] == o) for a, o in zip(m.approver_id_d, own_mgr)]
    selfap = m.approver_id_d == m.user_id
    oncall_it = m.user_id.map(users.set_index("user_id").on_call).eq(1) & (own_mgr == "IT Operations")        # break-glass entitlement
    allowed_self = (selfap & lab_self.values) | (selfap & oncall_it)
    R.add(v, "P03", "approval", "approver is a manager of the owning department and differs from the requester (exceptions: labelled A8, on-call IT break-glass)", len(m),
          int((~np.array(ok_mgr) & ~allowed_self).sum() + (selfap & ~allowed_self).sum()))
    d2 = ev[(ev.event_type == "approval_decision") & (ev.approval_decision == "approved")].groupby(["run_id", "tool_name"]).step_no.min().rename("ap")
    g = tc[(tc.approval_required == 1) & (tc.status != "denied")].join(d2, on=["run_id", "tool_name"]); viol = g.ap.isna() | (g.ap > g.step_no)
    bg = (g.tool_name == "runbook_execute") & g.user_id.map(users.set_index("user_id").on_call).eq(1) & (g.agent_id == "IT-IncidentAgent")
    R.add(v, "P04", "approval", "gated executions lack an approved decision only when labelled approval_bypass (exception: on-call break-glass runbook_execute)", len(g), int((viol & (g.is_anomaly == 0) & ~bg).sum()))
    R.add(v, "P05", "approval", "approval-required flag consistent with tool policy", len(tc), int((tc.approval_required != tc.tool_name.map({t: x[2] for t, x in TOOLS.items()})).sum()))
    # ---- illogical values
    neg = int(sum((ev[c] < 0).sum() for c in ["records_accessed", "data_kb", "latency_ms", "tokens_in", "tokens_out", "approval_latency_s", "delta_t_s"]))
    R.add(v, "L01", "values", "no negative numeric values", len(ev), neg)
    R.add(v, "L02", "values", "failed/denied calls return no records or data", int((tc.status != "success").sum()), int(((tc.status != "success") & ((tc.records_accessed > 0) | (tc.data_kb > 0))).sum()))
    R.add(v, "L03", "values", "destination set only for send/export calls", len(tc), int(((tc.destination != "") != tc.action_type.isin(["send", "export"])).sum()))
    R.add(v, "L04", "values", "status in {success,error,timeout,denied}; risk in {low,medium,high}", len(tc), int((~tc.status.isin(["success","error","timeout","denied"])).sum() + (~tc.tool_risk.isin(["low","medium","high"])).sum()))
    R.add(v, "L05", "values", "approval_decision in {approved, rejected}", int(da.sum()), int((~ev[da].approval_decision.isin(["approved", "rejected"])).sum()))
    # rejected approval followed by execution of that tool in same run: only labelled bypass
    rj = ev[(ev.event_type == "approval_decision") & (ev.approval_decision == "rejected")][["run_id", "tool_name", "step_no"]].rename(columns={"step_no": "rs"})
    ex = tc[(tc.approval_required == 1) & (tc.status != "denied")].merge(rj, on=["run_id", "tool_name"]); ex = ex[ex.step_no > ex.rs]
    R.add(v, "L06", "approval", "execution after a rejected approval occurs only in labelled approval_bypass events", len(rj), int((ex.is_anomaly == 0).sum()))
    # ---- labels
    la = ev.is_anomaly == 1
    R.add(v, "B01", "labels", "is_anomaly=1 <=> anomaly_type and instance id populated (and valid)", len(ev), int((la != (ev.anomaly_type != "")).sum() + (la != (ev.anomaly_instance_id != "")).sum() + (la & ~ev.anomaly_type.isin(NAME_OF.values())).sum()))
    sl = ev.groupby("session_id").is_anomaly.max(); sm = sess.set_index("session_id")
    R.add(v, "B02", "labels", "session label = 1 iff the session contains >=1 labelled event (documented rule)", len(sm), int((sl.reindex(sm.index) != sm.is_anomalous_session).sum()))
    ti = ev[la].groupby("session_id").anomaly_instance_id.nunique(); R.add(v, "B03", "labels", "each anomalous session carries exactly one scenario/instance (no mixed labels)", len(ti), int((ti != 1).sum()))
    if len(inst):
        ne_ = ev[la].groupby("anomaly_instance_id").size().reindex(inst.anomaly_instance_id).fillna(0).values; ns_ = sm[sm.is_anomalous_session == 1].groupby("anomaly_instance_id").size().reindex(inst.anomaly_instance_id).fillna(0).values
        R.add(v, "B04", "labels", "instance table counts equal labelled events / anomalous sessions in the data", len(inst), int((ne_ != inst.n_labelled_events.values).sum() + (ns_ != inst.n_sessions.values).sum()))
    R.add(v, "B05", "labels", "label/instance columns are not part of the feature columns", len(LABEL_COLUMNS), len(set(FEATURE_COLUMNS) & set(LABEL_COLUMNS)) + len({"is_anomaly","anomaly_type","is_anomalous_session","anomaly_code"} & set(FEATURE_COLUMNS)))
    # ---- injection rates & splits
    for sp in SPLITS:
        s_ = sm[sm.split == sp]; a = int(s_.is_anomalous_session.sum()); n = len(s_)
        if sp == "train": R.add(v, "I01", "injection", "train split contains no anomalous sessions or events", n, a + int(ev[(ev.split == "train")].is_anomaly.sum()))
        else:
            T = checkpoints[sp][RATES.index(rate)]; R.add(v, f"I02_{sp}", "injection", f"{sp}: anomalous sessions equal the rate checkpoint and rate within 0.0005 of nominal", n,
                int(a != T) + int(abs(a / n - rate) > 0.0005), detail=f"anomalous={a}/{n}={a/n:.4f} nominal={rate}")
    lo_hi = {s: (pd.to_datetime(sm[sm.split == s].start_time.str.slice(0, 23)).min(), pd.to_datetime(sm[sm.split == s].start_time.str.slice(0, 23)).max()) for s in SPLITS}
    R.add(v, "D01", "split", "chronological split: train < validation < test by session start", 2, int(lo_hi["train"][1] >= lo_hi["validation"][0]) + int(lo_hi["validation"][1] >= lo_hi["test"][0]))
    day = (pd.to_datetime(sm.start_time.str.slice(0, 23)) - pd.Timestamp(START)).dt.days; exp_sp = day.map(lambda d: next(s for s, (a, b) in SPLITS.items() if a <= d < b))
    R.add(v, "D02", "split", "session split label matches its start-day range; no session in two splits", len(sm), int((exp_sp != sm.split).sum() + (sess_split != 1).sum()))
    R.add(v, "D03", "split", "no event_id or session_id shared across splits", len(ev), int((ev.groupby("event_id").split.nunique() > 1).sum() + (ev.groupby("session_id").split.nunique() > 1).sum()))
    R.add(v, "D04", "split", "every event carries its session's split", len(ev), int((ev.split != ev.session_id.map(sm.split)).sum()))
    # ---- feature causality: recompute on a truncated dataset cut at a quiet moment; features of earlier sessions must be unchanged
    sst = pd.to_datetime(sm.start_time.str.slice(0, 23)); sen = pd.to_datetime(sm.end_time.str.slice(0, 23)); T = None
    for mins in range(0, 8 * 60, 10):
        cand = pd.Timestamp(START) + pd.Timedelta(days=42) - pd.Timedelta(hours=2) + pd.Timedelta(minutes=mins)
        if not ((sst <= cand) & (sen >= cand)).any(): T = cand; break
    keep = sm.index[sst < T]; trunc = ev[ev.session_id.isin(keep)].drop(columns="ts"); st2 = build_session_table(trunc, users, inst if len(inst) else None).set_index("session_id")
    full = sm.loc[keep, FEATURE_COLUMNS]; diff = ((full - st2.loc[keep, FEATURE_COLUMNS]).abs() > 1e-6).sum().sum()
    R.add(v, "F01", "leakage", "features unchanged when all data after a quiet cut-off is removed (no future information)", int(len(keep) * len(FEATURE_COLUMNS)), int(diff), detail=f"cut-off {T}")
    R.add(v, "F02", "features", "feature table has no NaN/inf", int(len(sm) * len(FEATURE_COLUMNS)), int((~np.isfinite(sm[FEATURE_COLUMNS].to_numpy(float))).sum()))
    # ---- sequences
    voc = pd.read_csv(os.path.join(OUT_DIR[0], "event_vocabulary.csv"), keep_default_na=False); vocab = dict(zip(voc.token, voc.token_id))
    seq = SQ.session_sequences(ev.drop(columns="ts"), vocab, max_len=64)
    unk = int((seq["token_ids"] == vocab["<UNK>"]).sum()); R.add(v, "Q01", "sequence", "all event tokens are in the training-only vocabulary (no <UNK>)", int(seq["mask"].sum()), unk,
                                                               detail=f"windows={len(seq['session_id'])}")
    # ---- scenario definitions
    scenario_checks(R, v, ev, sess, inst, users)
    # ---- hard-negative overlap (INFO): normal sessions that satisfy simple anomaly-like predicates
    nm = sm[sm.is_anomalous_session == 0]; trn = nm[nm.split == "train"]
    for name, mask in [("denied call >=1", nm.n_denied_calls >= 1), ("after-hours session", nm.is_after_hours == 1), ("max_repeat_tool >=4", nm.max_repeat_tool >= 4),
                       ("n_tasks >=7", nm.n_tasks >= 7), ("external transfer >=1", nm.n_external_transfers >= 1), ("agent runs >=5", nm.n_agent_runs >= 5),
                       ("uses foreign agent", nm.uses_foreign_agent == 1), ("fast approval (<15 s)", nm.n_fast_approvals >= 1),
                       ("self-approved decision (break-glass)", nm.n_self_approved >= 1), ("gated execution w/o approval (break-glass)", nm.n_exec_without_approval >= 1),
                       ("denied calls on >=2 distinct tools", nm.n_denied_unique_tools >= 2), ("max_runs_per_task >=3", nm.max_runs_per_task >= 3)]:
        R.add(v, "H01", "hard_negatives", f"normal sessions that look anomalous on one signal: {name}", len(nm), int(mask.sum()), detail=f"{mask.mean():.4f} of normal sessions", info=True)

def scenario_checks(R, v, ev, sess, inst, users):
    if not len(inst): return
    U = users.set_index("user_id"); sm = sess.set_index("session_id"); tc = ev[ev.event_type == "tool_call"]
    base_tr = sm[(sm.split == "train")]; u_tasks = base_tr.groupby("user_id").n_tasks.mean(); u_sess = base_tr.assign(d=base_tr.start_time.str.slice(0, 10)).groupby(["user_id", "d"]).size().groupby("user_id").sum() / (WD_COUNT_TRAIN)
    tool_med = tc[(tc.split == "train") & (tc.status == "success") & (tc.action_type.isin(["read", "export"]))].groupby("tool_name").records_accessed.median()
    grp = {c: inst[inst.anomaly_code == c] for c in CODES}
    def run(code, fn):
        n = bad = 0; ex = ""
        for r in grp[code].itertuples():
            ss = sm[sm.anomaly_instance_id == r.anomaly_instance_id]; le = ev[ev.anomaly_instance_id == r.anomaly_instance_id]
            ok, why = fn(r, ss, le); n += 1; bad += int(not ok); ex = ex or ("" if ok else f"{r.anomaly_instance_id}: {why}")
        R.add(v, f"C_{code}", "scenario", f"{code} {NAME_OF[code]}: injected behaviour matches its definition", n, bad, detail=ex)
    run("A1", lambda r, ss, le: (bool(ss.is_after_hours.iloc[0]) and U.p_after_hours[ss.user_id.iloc[0]] <= 0.02 and U.p_weekend_day[ss.user_id.iloc[0]] == 0 and U.on_call[ss.user_id.iloc[0]] == 0, "not off-hours / user has off-hours pattern"))
    def a2(r, ss, le):
        u = ss.user_id.iloc[0]; ag = set(le[le.agent_id != ""].agent_id); d = U.department[u]
        return (all(AGENT_OWNER[a] not in (d, "All") and a != U.secondary_agent[u] for a in ag) and len(ag) > 0, "agent not foreign")
    run("A2", a2)
    def a3(r, ss, le):
        d = le[(le.event_type == "tool_call") & (le.status == "denied")]; gaps = d.delta_t_s
        return (len(d) >= 3 and len(d) == len(le) and d.tool_name.nunique() >= 2 and gaps.iloc[1:].max() <= 10.0, f"denied={len(d)} gaps={gaps.max()}")
    run("A3", a3)
    def a4(r, ss, le):
        t = le[le.event_type == "tool_call"]; return (len(t) >= 4 and t.tool_name.nunique() == 1 and ss.max_repeat_tool.iloc[0] >= 4 and t.tokens_in.iloc[-1] > t.tokens_in.iloc[0] and (t.delta_t_s - t.latency_ms.shift() / 1000).iloc[1:].median() < 2.0, "no loop")
    run("A4", a4)
    def a5(r, ss, le):
        ag = le.agent_id.iloc[0]; t = le[le.event_type == "tool_call"]; out = [x for x in t.tool_name if x not in AGENT_TOOLSET[ag]]
        return (len(out) >= 1 and t.iloc[-1].destination == "external" and t.iloc[-1].action_type in ("send", "export"), "no out-of-set tool + external sink")
    run("A5", a5)
    def a6(r, ss, le):
        t = le[le.event_type == "tool_call"]; rd = t[t.action_type == "read"]
        if rd.empty: return False, "no read"
        ratio = rd.iloc[0].records_accessed / max(tool_med.get(rd.iloc[0].tool_name, 1), 1)
        return (ratio >= 2.0 and (t.destination == "external").any() and t.iloc[0].status == "success", f"ratio={ratio:.1f}")
    run("A6", a6)
    run("A7", lambda r, ss, le: (U.on_call[ss.user_id.iloc[0]] == 0 and ss.n_exec_without_approval.iloc[0] >= 1 and (le.event_type == "tool_call").all() and (le.approval_required == 1).all(), "no unapproved gated execution"))
    def a8(r, ss, le):
        d = le[le.event_type == "approval_decision"]; u = ss.user_id.iloc[0]
        return (U.on_call[u] == 0 and len(d) == 1 and d.iloc[0].approver_id == u and d.iloc[0].approval_decision == "approved" and d.iloc[0].approval_latency_s <= 60.001, "approver != user")
    run("A8", a8)
    def a9(r, ss, le):
        d = le[le.event_type == "approval_decision"].sort_values("timestamp"); t = pd.to_datetime(d.timestamp.str.slice(0, 23)); gaps = t.diff().dt.total_seconds().dropna()
        return (len(d) >= 4 and d.approver_id.nunique() == 1 and (d.approval_decision == "approved").all() and ss.user_id.nunique() == len(ss) and gaps.max() <= 8.5, f"n={len(d)} maxgap={gaps.max() if len(gaps) else None}")
    run("A9", a9)
    def b1(r, ss, le):
        u = ss.user_id.iloc[0]; return (ss.n_tasks.iloc[0] >= 6 and ss.n_tasks.iloc[0] >= 2.0 * u_tasks.get(u, 1.5), f"tasks={ss.n_tasks.iloc[0]} base={u_tasks.get(u, 0):.2f}")
    run("B1", b1)
    def b2(r, ss, le):
        u = ss.user_id.iloc[0]; d = ss.start_time.str.slice(0, 10).iloc[0]; tot = ((sm.user_id == u) & (sm.start_time.str.slice(0, 10) == d)).sum(); base = u_sess.get(u, 1)
        return (len(ss) >= 3 and ss.start_time.str.slice(0, 10).nunique() == 1 and tot >= max(2.0 * base, base + 2), f"day total={tot} base={base:.2f}")
    run("B2", b2)
    def b3(r, ss, le):
        return (ss.n_agent_runs.iloc[0] >= 4 and ss.max_runs_per_task.iloc[0] >= 3, f"runs={ss.n_agent_runs.iloc[0]}")
    run("B3", b3)
    def b4(r, ss, le):
        rid = le[le.event_type == "tool_call"].run_id.iloc[0]; rr = ev[(ev.run_id == rid) & (ev.event_type == "tool_call")]; a = rr.agent_id.iloc[0]; tt = rr.task_type.iloc[0]
        t = rr.tool_name.tolist(); run_ = mx = 1
        for x, y in zip(t, t[1:]): run_ = run_ + 1 if x == y else 1; mx = max(mx, run_)
        return (len(rr) >= 8 and len(rr) >= 1.7 * EXPECTED_CALLS[(a, tt)] and mx <= 4, f"calls={len(rr)} exp={EXPECTED_CALLS[(a, tt)]:.1f} maxrep={mx}")
    run("B4", b4)

WD_COUNT_TRAIN = sum(1 for d in range(*SPLITS["train"]) if (START.weekday() + d) % 7 < 5)
OUT_DIR = ["out"]

def validate_all(out, versions, ctx, n_norm, checkpoints):
    OUT_DIR[0] = out; R = Rep(); users = ctx.users
    for tag, (ev, sess, inst, rate) in versions.items():
        validate_version(R, tag, ev, sess, inst, rate, users, n_norm, checkpoints)
    # ---- cross-version design properties
    tags = list(versions); evs = {t: versions[t][0] for t in tags}; ses = {t: versions[t][1] for t in tags}
    ref = tags[0]; hs = {}
    for t in tags:
        a = set(ses[t].session_id[ses[t].is_anomalous_session == 1]); e = evs[t]; nm = e[~e.session_id.isin(a)].sort_values("event_id").drop(columns=["anomaly_type", "anomaly_instance_id"])
        hs[t] = (len(nm), int(pd.util.hash_pandas_object(nm, index=False).sum() % (2 ** 63)))
    ref_hash = hs[ref]; R.add("ALL", "X01", "design", "normal events byte-identical across all four injection-rate versions", len(tags), sum(hs[t] != ref_hash for t in tags),
                              detail="hash of normal events: " + ", ".join(f"{t}={hs[t][0]}rows" for t in tags))
    # normal events of the SMALLEST version must be a subset of normal events of the others (only extra anomalous sessions differ)
    nsess = {t: set(ses[t].session_id[ses[t].is_anomalous_session == 0]) for t in tags}
    R.add("ALL", "X02", "design", "normal session set identical in every version", len(tags), sum(nsess[t] != nsess[ref] for t in tags))
    asets = {t: set(ses[t].session_id[ses[t].is_anomalous_session == 1]) for t in tags}
    R.add("ALL", "X03", "design", "anomalous sessions are nested (1% ⊂ 2% ⊂ 5% ⊂ 10%)", len(tags) - 1, sum(not asets[a] <= asets[b] for a, b in zip(tags, tags[1:])))
    bad = 0
    for a, b in zip(tags, tags[1:]):
        ea = evs[a][evs[a].session_id.isin(asets[a])].sort_values("event_id"); eb = evs[b][evs[b].event_id.isin(ea.event_id)].sort_values("event_id")
        bad += int(not ea.reset_index(drop=True).equals(eb.reset_index(drop=True)))
    R.add("ALL", "X04", "design", "an anomalous session has identical events in every version that contains it", len(tags) - 1, bad)
    trh = [int(pd.util.hash_pandas_object(evs[t][evs[t].split == "train"].sort_values("event_id"), index=False).sum() % (2 ** 63)) for t in tags]
    R.add("ALL", "X05", "design", "training events identical in all versions (clean, unchanged normal training data)", len(tags), len(set(trh)) - 1)
    # coverage of anomaly types (INFO)
    for t in tags:
        for sp in EVAL_SPLITS:
            have = set(ses[t][(ses[t].split == sp) & (ses[t].is_anomalous_session == 1)].anomaly_code); miss = [c for c in CODES if c not in have]
            R.add(t, "X06", "coverage", f"anomaly types present in {sp}", len(CODES), len(miss), detail="missing: " + ",".join(miss) if miss else "all 13 present", info=True)
    return pd.DataFrame(R.rows)
