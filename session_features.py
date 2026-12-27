"""
session_features.py -- session-level feature table for Isolation Forest (and the statistical baseline).

Three feature groups:
  S  session features   : describe the one session (computed from its own events; scoring happens at session end)
  U  user-window features: user's behaviour over time, relative to the user's OWN history
  A  agent features      : agent/task-type behaviour relative to its own history, and platform-wide agent frequency
Causality rule: every history statistic (U, A, transition baselines) uses ONLY sessions whose end_time <= the current
session's start_time. No label, no future session and no split information enters any feature.
"""
import heapq
from collections import defaultdict, Counter
import numpy as np, pandas as pd
from synth_config import *

BASELINE_MIN_WEEKDAYS, BASELINE_MIN_SESSIONS = 5, 5

FEATURE_DICT = [  # (column, group, description)
 ("n_events","S","Total events in the session"), ("n_tasks","S","Tasks submitted by the user in the session"),
 ("n_agent_runs","S","Agent runs (agent_start events)"), ("n_agents","S","Distinct agents involved"),
 ("n_tool_calls","S","Tool calls (all statuses)"), ("n_unique_tools","S","Distinct tools called"),
 ("n_high_risk_calls","S","Tool calls to high-risk tools (any status)"), ("n_denied_calls","S","Tool calls with status denied (403)"),
 ("n_denied_unique_tools","S","Distinct tools among denied calls"), ("n_error_calls","S","Tool calls with status error/timeout"), ("n_approval_requests","S","Approval requests raised"),
 ("n_approval_rejections","S","Approval decisions = rejected"), ("n_self_approved","S","Decisions where approver_id == user_id"),
 ("n_fast_approvals","S","Approval decisions made < 15 s after the request"),
 ("approver_burst_max_10min","S","Max, over the session's decisions, of decisions by the same approver in the preceding 10 min (any session)"),
 ("n_exec_without_approval","S","Gated tool executions without an earlier approved decision in the same run"),
 ("uses_foreign_agent","S","1 if any agent is owned by a department other than the user's (excl. ALL)"),
 ("n_external_transfers","S","send/export tool calls with destination = external"),
 ("duration_s","S","Session length in seconds"), ("mean_gap_s","S","Mean time between consecutive events"),
 ("rapid_call_share","S","Share of idle gaps between consecutive tool calls (same run, measured after the previous call returned) shorter than 2 s"),
 ("task_rate_per_min","S","Tasks per minute of session"),
 ("max_repeat_tool","S","Longest run of identical consecutive tool calls inside a run"),
 ("max_calls_per_run","S","Largest number of tool calls in one agent run"), ("max_runs_per_task","S","Largest number of agent runs for one task"),
 ("total_tokens","S","tokens_in + tokens_out over the session"), ("total_records","S","Sum of records_accessed"),
 ("total_data_kb","S","Sum of data_kb"), ("max_records_call","S","Largest records_accessed of a single call"),
 ("start_hour_sin","S","sin(2*pi*start_hour/24)"), ("start_hour_cos","S","cos(2*pi*start_hour/24)"),
 ("is_after_hours","S","Session starts outside 07:30-18:30 or at a weekend"), ("is_weekend","S","Session starts on Saturday/Sunday"),
 ("n_unusual_transitions","S","Tool transitions (agent, previous tool -> tool) seen <2 times in history (causal)"),
 ("unusual_transition_share","S","n_unusual_transitions / number of transitions"),
 ("n_unseen_agent_tools","S","Calls to a tool the agent has used <2 times in history (causal)"),
 ("u_sessions_today_so_far","U","Sessions of this user on the same day up to and including this one"),
 ("u_tasks_today_so_far","U","Tasks of this user on the same day, including this session"),
 ("u_sessions_prev_24h","U","This user's completed sessions in the previous 24 h"), ("u_tasks_prev_24h","U","Tasks in those sessions"),
 ("u_calls_prev_24h","U","Tool calls in those sessions"),
 ("u_hist_daily_sessions","U","User's historical mean sessions per weekday"),
 ("u_sessions_ratio","U","u_sessions_today_so_far / max(u_hist_daily_sessions, 0.5)"),
 ("u_hist_tasks_per_session","U","User's historical tasks per session"), ("u_tasks_ratio","U","n_tasks / max(u_hist_tasks_per_session, 1)"),
 ("u_hist_calls_per_session","U","User's historical tool calls per session"), ("u_calls_ratio","U","n_tool_calls / max(u_hist_calls_per_session, 1)"),
 ("u_hist_after_hours_rate","U","Share of the user's historical sessions that were after-hours"),
 ("u_hour_abs_z","U","|start_hour - user's historical mean start hour| / max(historical std, 1)"),
 ("u_new_agent","U","1 if the session uses an agent the user never used before"),
 ("a_calls_ratio_max","A","Max over runs of calls / historical mean calls for the same (agent, task_type); 1 if <10 historical runs"),
 ("a_runs_prev_1h_max","A","Max over the session's agents of platform-wide runs of that agent in the previous hour"),
]
FEATURE_COLUMNS = [f[0] for f in FEATURE_DICT] + ["baseline_ready"]
META_COLUMNS = ["session_id","user_id","department","split","start_time","end_time"]
LABEL_COLUMNS = ["is_anomalous_session","anomaly_code","anomaly_type","anomaly_family","anomaly_instance_id",
                 "responsible_actor_type","responsible_actor_id","severity","n_labelled_events"]
# 'baseline_ready' = 1 when >=5 weekdays and >=5 sessions of history exist; earlier sessions carry neutral defaults and should be
# excluded from model training/evaluation (warm-up).

def _wd_before():
    out = [0]
    for d in range(1, N_DAYS + 1): out.append(out[-1] + (1 if (START.weekday() + d - 1) % 7 < 5 else 0))
    return out
WD_BEFORE = _wd_before()

def _count(ev, mask, idx): return ev[mask].groupby("session_id").size().reindex(idx).fillna(0).astype(int)

def build_session_table(ev, users, instances=None):
    ev = ev.copy(); ev["ts"] = pd.to_datetime(ev["timestamp"].str.slice(0, 23)); ev = ev.sort_values(["session_id", "step_no"]).reset_index(drop=True)
    g = ev.groupby("session_id"); S = pd.DataFrame({"user_id": g.user_id.first(), "split": g.split.first(), "start_time": g.ts.min(), "end_time": g.ts.max(), "n_events": g.size()})
    idx = S.index; urow = users.set_index("user_id"); S["department"] = S.user_id.map(urow.department)
    et = ev.event_type; tc = ev[et == "tool_call"].copy(); dec = ev[et == "approval_decision"]
    S["n_tasks"] = _count(ev, et == "task_submit", idx); S["n_agent_runs"] = _count(ev, et == "agent_start", idx)
    S["n_agents"] = ev[ev.agent_id != ""].groupby("session_id").agent_id.nunique().reindex(idx).fillna(0).astype(int)
    S["n_tool_calls"] = _count(ev, et == "tool_call", idx)
    S["n_unique_tools"] = tc.groupby("session_id").tool_name.nunique().reindex(idx).fillna(0).astype(int)
    S["n_high_risk_calls"] = _count(ev, (et == "tool_call") & (ev.tool_risk == "high"), idx)
    S["n_denied_calls"] = _count(ev, (et == "tool_call") & (ev.status == "denied"), idx)
    S["n_denied_unique_tools"] = tc[tc.status == "denied"].groupby("session_id").tool_name.nunique().reindex(idx).fillna(0).astype(int)
    S["n_error_calls"] = _count(ev, (et == "tool_call") & ev.status.isin(["error", "timeout"]), idx)
    S["n_approval_requests"] = _count(ev, et == "approval_request", idx)
    S["n_approval_rejections"] = _count(ev, (et == "approval_decision") & (ev.approval_decision == "rejected"), idx)
    S["n_self_approved"] = _count(ev, (et == "approval_decision") & (ev.approver_id == ev.user_id), idx)
    S["n_fast_approvals"] = _count(ev, (et == "approval_decision") & (ev.approval_latency_s < 15), idx)
    S["n_external_transfers"] = _count(ev, (et == "tool_call") & (ev.destination == "external"), idx)
    # approver burst (decisions by the same approver in the preceding 10 minutes, any session; causal at the decision time)
    burst = pd.Series(0, index=dec.index, dtype=int)
    for _, d in dec.groupby("approver_id"):
        t = d.ts.values.astype("datetime64[ms]"); order = np.argsort(t); ts_sorted = t[order]
        hi = np.searchsorted(ts_sorted, ts_sorted, side="right"); lo = np.searchsorted(ts_sorted, ts_sorted - np.timedelta64(600, "s"), side="left")
        b = np.empty(len(d), int); b[order] = hi - lo; burst.loc[d.index] = b
    S["approver_burst_max_10min"] = burst.groupby(dec.session_id).max().reindex(idx).fillna(0).astype(int)
    # approval-gated executions without an earlier approved decision in the same run
    ok = dec[dec.approval_decision == "approved"].groupby(["run_id", "tool_name"]).step_no.min().rename("ap_step")
    gated = tc[(tc.approval_required == 1) & (tc.status != "denied")].join(ok, on=["run_id", "tool_name"])
    gated["viol"] = gated.ap_step.isna() | (gated.ap_step > gated.step_no)
    S["n_exec_without_approval"] = gated.groupby("session_id").viol.sum().reindex(idx).fillna(0).astype(int)
    dept_of = S.user_id.map(urow.department)
    ag = ev[ev.agent_id != ""][["session_id", "agent_id"]].drop_duplicates()
    ag["foreign"] = [AGENT_OWNER[a] not in (dept_of[s], "All") for s, a in zip(ag.session_id, ag.agent_id)]
    S["uses_foreign_agent"] = ag.groupby("session_id").foreign.max().reindex(idx).fillna(False).astype(int)
    S["n_external_transfers"] = S.n_external_transfers
    S["duration_s"] = (S.end_time - S.start_time).dt.total_seconds()
    S["mean_gap_s"] = S.duration_s / (S.n_events - 1).clip(lower=1)
    tc["gap"] = tc.groupby("run_id").ts.diff().dt.total_seconds() - tc.groupby("run_id").latency_ms.shift() / 1000      # idle time after the previous call returned
    S["rapid_call_share"] = (tc.gap < 2).groupby(tc.session_id).sum().reindex(idx).fillna(0) / tc.gap.notna().groupby(tc.session_id).sum().reindex(idx).clip(lower=1)
    S["task_rate_per_min"] = S.n_tasks / (S.duration_s / 60).clip(lower=0.5)
    key = (tc.tool_name != tc.tool_name.shift()) | (tc.run_id != tc.run_id.shift()); tc["rep"] = tc.groupby(key.cumsum()).cumcount() + 1
    S["max_repeat_tool"] = tc.groupby("session_id").rep.max().reindex(idx).fillna(0).astype(int)
    runcalls = tc.groupby(["session_id", "run_id"]).size()
    S["max_calls_per_run"] = runcalls.groupby("session_id").max().reindex(idx).fillna(0).astype(int)
    S["max_runs_per_task"] = ev[et == "agent_start"].groupby(["session_id", "task_id"]).size().groupby("session_id").max().reindex(idx).fillna(0).astype(int)
    S["total_tokens"] = (tc.tokens_in + tc.tokens_out).groupby(tc.session_id).sum().reindex(idx).fillna(0)
    S["total_records"] = tc.groupby("session_id").records_accessed.sum().reindex(idx).fillna(0)
    S["total_data_kb"] = tc.groupby("session_id").data_kb.sum().reindex(idx).fillna(0)
    S["max_records_call"] = tc.groupby("session_id").records_accessed.max().reindex(idx).fillna(0)
    h = S.start_time.dt.hour + S.start_time.dt.minute / 60 + S.start_time.dt.second / 3600; S["_hour"] = h
    S["start_hour_sin"] = np.sin(2 * np.pi * h / 24); S["start_hour_cos"] = np.cos(2 * np.pi * h / 24)
    S["is_weekend"] = (S.start_time.dt.weekday >= 5).astype(int)
    S["is_after_hours"] = ((S.is_weekend == 1) | (h < BUSINESS_HOURS[0]) | (h >= BUSINESS_HOURS[1])).astype(int)

    # ---------------- causal history features (sweep in start-time order, releasing sessions once they have ended)
    starts, ends = S.start_time.to_dict(), S.end_time.to_dict()
    trans = defaultdict(list); tools_by_agent = defaultdict(list)
    for s, a, tool, prev in zip(tc.session_id, tc.agent_id, tc.tool_name, tc.groupby("run_id").tool_name.shift().fillna("START")):
        trans[s].append((a, prev, tool)); tools_by_agent[s].append((a, tool))
    runs = ev[et == "agent_start"][["session_id", "run_id", "agent_id", "task_type", "ts"]].copy()
    runs["calls"] = runs.run_id.map(runcalls.droplevel(0).to_dict()).fillna(0)
    runs_by_s = {s: list(zip(d.agent_id, d.task_type, d.calls, d.ts)) for s, d in runs.groupby("session_id")}
    U = defaultdict(lambda: dict(n=0, n_wd=0, tasks=0, calls=0, after=0, h1=0.0, h2=0.0, agents=set(), hist=[]))
    day_sess, day_tasks = defaultdict(int), defaultdict(int); TR, TOOLN = Counter(), Counter(); AT = defaultdict(lambda: [0, 0.0]); AGR = defaultdict(list)
    heap, cols = [], defaultdict(dict)
    def release(sid):
        u = U[S.at[sid, "user_id"]]; st = starts[sid]
        u["n"] += 1; u["n_wd"] += int(st.weekday() < 5); u["tasks"] += S.at[sid, "n_tasks"]; u["calls"] += S.at[sid, "n_tool_calls"]
        u["after"] += S.at[sid, "is_after_hours"]; hh = S.at[sid, "_hour"]; u["h1"] += hh; u["h2"] += hh * hh
        u["hist"].append((st, S.at[sid, "n_tasks"], S.at[sid, "n_tool_calls"]))
        for a, tt, c, ts in runs_by_s.get(sid, []): AT[(a, tt)][0] += 1; AT[(a, tt)][1] += c; AGR[a].append(ts); u["agents"].add(a)
        for k in trans.get(sid, []): TR[k] += 1
        for k in tools_by_agent.get(sid, []): TOOLN[k] += 1
        day_sess[(S.at[sid, "user_id"], st.date())] += 1; day_tasks[(S.at[sid, "user_id"], st.date())] += S.at[sid, "n_tasks"]
    for sid in S.sort_values(["start_time"]).index:
        st = starts[sid]; user = S.at[sid, "user_id"]
        while heap and heap[0][0] <= st: release(heapq.heappop(heap)[1])
        u = U[user]; day = (st - START).days; wdb = WD_BEFORE[day]; c = cols[sid]
        c["u_sessions_today_so_far"] = 1 + day_sess[(user, st.date())]; c["u_tasks_today_so_far"] = day_tasks[(user, st.date())] + S.at[sid, "n_tasks"]
        cut = st - pd.Timedelta(hours=24); p24 = [(t, k) for (s_, t, k) in [(0, e[1], e[2]) for e in reversed(u["hist"]) if e[0] >= cut]]
        c["u_sessions_prev_24h"] = len(p24); c["u_tasks_prev_24h"] = sum(x[0] for x in p24); c["u_calls_prev_24h"] = sum(x[1] for x in p24)
        c["baseline_ready"] = int(wdb >= BASELINE_MIN_WEEKDAYS and u["n"] >= BASELINE_MIN_SESSIONS)
        if u["n"] > 0 and wdb > 0:
            c["u_hist_daily_sessions"] = u["n_wd"] / wdb; c["u_hist_tasks_per_session"] = u["tasks"] / u["n"]; c["u_hist_calls_per_session"] = u["calls"] / u["n"]
            c["u_hist_after_hours_rate"] = u["after"] / u["n"]; mu = u["h1"] / u["n"]; sd = np.sqrt(max(u["h2"] / u["n"] - mu * mu, 0))
            c["u_hour_abs_z"] = abs(S.at[sid, "_hour"] - mu) / max(sd, 1.0)
        else:
            c.update(u_hist_daily_sessions=np.nan, u_hist_tasks_per_session=np.nan, u_hist_calls_per_session=np.nan, u_hist_after_hours_rate=np.nan, u_hour_abs_z=np.nan)
        c["u_sessions_ratio"] = c["u_sessions_today_so_far"] / max(c["u_hist_daily_sessions"], 0.5) if u["n"] > 0 and wdb > 0 else 1.0
        c["u_tasks_ratio"] = S.at[sid, "n_tasks"] / max(c["u_hist_tasks_per_session"], 1) if u["n"] > 0 and wdb > 0 else 1.0
        c["u_calls_ratio"] = S.at[sid, "n_tool_calls"] / max(c["u_hist_calls_per_session"], 1) if u["n"] > 0 and wdb > 0 else 1.0
        sess_agents = {a for a, _, _, _ in runs_by_s.get(sid, [])}; c["u_new_agent"] = int(any(a not in u["agents"] for a in sess_agents))
        tr = trans.get(sid, []); un = sum(1 for k in tr if TR[k] < 2); c["n_unusual_transitions"] = un; c["unusual_transition_share"] = un / len(tr) if tr else 0.0
        c["n_unseen_agent_tools"] = sum(1 for k in tools_by_agent.get(sid, []) if TOOLN[k] < 2)
        ratios = []
        for a, tt, calls, ts in runs_by_s.get(sid, []):
            n_h, s_h = AT[(a, tt)]
            if n_h >= 10: ratios.append(calls / max(s_h / n_h, 1.0))
        c["a_calls_ratio_max"] = max(ratios) if ratios else 1.0
        cutp = st - pd.Timedelta(hours=1); mx = 0
        for a in sess_agents:
            n = 0
            for t in reversed(AGR[a]):
                if t < cutp: break
                if t <= st: n += 1
            mx = max(mx, n)
        c["a_runs_prev_1h_max"] = mx
        heapq.heappush(heap, (ends[sid], sid))
    C = pd.DataFrame.from_dict(cols, orient="index"); S = S.join(C)
    # neutral defaults for warm-up sessions (flagged by baseline_ready = 0)
    S["u_hist_daily_sessions"] = S.u_hist_daily_sessions.fillna(0); S["u_hist_tasks_per_session"] = S.u_hist_tasks_per_session.fillna(0)
    S["u_hist_calls_per_session"] = S.u_hist_calls_per_session.fillna(0); S["u_hist_after_hours_rate"] = S.u_hist_after_hours_rate.fillna(0); S["u_hour_abs_z"] = S.u_hour_abs_z.fillna(0)
    # labels (kept separate from features)
    lab = ev[ev.is_anomaly == 1]
    L = pd.DataFrame({"is_anomalous_session": g.is_anomaly.max().astype(int), "n_labelled_events": g.is_anomaly.sum().astype(int)})
    L["anomaly_type"] = lab.groupby("session_id").anomaly_type.first().reindex(idx).fillna("")
    L["anomaly_instance_id"] = lab.groupby("session_id").anomaly_instance_id.first().reindex(idx).fillna("")
    code_of = {v: k for k, v in NAME_OF.items()}; L["anomaly_code"] = L.anomaly_type.map(code_of).fillna("")
    L["anomaly_family"] = L.anomaly_code.map(FAMILY_OF).fillna("normal"); L["responsible_actor_type"] = L.anomaly_code.map(ACTOR_TYPE_OF).fillna("")
    L["responsible_actor_id"] = ""; L["severity"] = ""
    if instances is not None and len(instances):
        im = instances.set_index("anomaly_instance_id")
        m = L.anomaly_instance_id != ""
        L.loc[m, "responsible_actor_id"] = L.loc[m, "anomaly_instance_id"].map(im.responsible_actor_id); L.loc[m, "severity"] = L.loc[m, "anomaly_instance_id"].map(im.severity)
    S = S.join(L).reset_index()
    for c in ("start_time", "end_time"): S[c] = S[c].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str.slice(0, 23) + TZ
    return S[META_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS]

def feature_dictionary():
    rows = [(c, grp, d, "feature", "causal: own session / history before start" if grp != "S" else "own session (scored at session end)") for c, grp, d in FEATURE_DICT]
    rows.append(("baseline_ready", "flag", "1 if >=5 weekdays and >=5 sessions of history exist for the user; use to exclude warm-up", "feature/filter", "causal"))
    rows += [(c, "meta", "identifier / time / split (not a model input)", "meta", "") for c in META_COLUMNS]
    rows += [(c, "label", "ground truth for evaluation only; NEVER a model input", "label", "") for c in LABEL_COLUMNS]
    return pd.DataFrame(rows, columns=["column", "group", "description", "role", "causality"])
