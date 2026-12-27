"""Mutation test: inject known defects into a copy of a dataset version and confirm the validator flags them."""
import sys, pandas as pd, numpy as np
sys.path.insert(0, '.')
import validate_dataset as V
from simulation import Ctx
from synth_config import *
out = "out"; tag = "rate_05pct"; V.OUT_DIR[0] = out
ctx = Ctx(); users = ctx.users
from generate_synthetic_logs import STR_COLS
ev0 = pd.read_csv(f"{out}/events_{tag}.csv"); ev0[STR_COLS] = ev0[STR_COLS].fillna("")
se0 = pd.read_csv(f"{out}/sessions_{tag}.csv"); se0[["anomaly_code","anomaly_type","anomaly_family","anomaly_instance_id","responsible_actor_type","responsible_actor_id","severity"]] = se0[["anomaly_code","anomaly_type","anomaly_family","anomaly_instance_id","responsible_actor_type","responsible_actor_id","severity"]].fillna("")
in0 = pd.read_csv(f"{out}/anomaly_instances_{tag}.csv")
summ = pd.read_csv(f"{out}/dataset_summary.csv"); n_norm = {r.split: r.n_normal_sessions for r in summ[summ.version == tag].itertuples()}
cps = {s: [int(round(r * n_norm[s] / (1 - r))) for r in RATES] for s in EVAL_SPLITS}
def run(mut):
    ev, se, inst = ev0.copy(), se0.copy(), in0.copy(); mut(ev, se, inst); R = V.Rep()
    try: V.validate_version(R, tag, ev, se, inst, 0.05, users, n_norm, cps)
    except Exception as e: return {"CRASH:" + type(e).__name__} | {r["check_id"] for r in R.rows if r["status"] == "FAIL"}
    return {r["check_id"] for r in R.rows if r["status"] == "FAIL"}
def m_dup(ev, se, i): ev.loc[5, "event_id"] = ev.loc[4, "event_id"]
def m_time(ev, se, i): ev.loc[ev.index[ev.event_type == "tool_call"][10], "timestamp"] = "2026-08-03T00:00:00.000+08:00"
def m_ref(ev, se, i): ev.loc[ev.index[ev.event_type == "tool_call"][3], "tool_name"] = "not_a_tool"
def m_actor(ev, se, i): ev.loc[ev.index[ev.event_type == "tool_call"][3], "actor_id"] = ev.loc[ev.index[ev.event_type == "tool_call"][3], "user_id"]
def m_selfappr(ev, se, i): j = ev.index[(ev.event_type == "approval_decision") & (ev.is_anomaly == 0)][0]; ev.loc[j, ["approver_id", "actor_id"]] = ev.loc[j, "user_id"]
def m_label(ev, se, i): j = ev.index[ev.is_anomaly == 1][0]; ev.loc[j, "anomaly_type"] = ""
def m_trainlab(ev, se, i): j = ev.index[ev.split == "train"][100]; ev.loc[j, ["is_anomaly", "anomaly_type", "anomaly_instance_id"]] = [1, "agent_tool_loop", "AI-X"]
def m_split(ev, se, i): ev.loc[ev.session_id == ev.session_id.iloc[0], "split"] = "test"
def m_noappr(ev, se, i): j = ev.index[(ev.event_type == "approval_decision") & (ev.is_anomaly == 0)][0]; ev.loc[j, "approval_decision"] = "rejected"
def m_neg(ev, se, i): ev.loc[ev.index[ev.event_type == "tool_call"][7], "records_accessed"] = -5
def m_a4(ev, se, i):
    r = i[i.anomaly_code == "A4"].anomaly_instance_id.iloc[0]; j = ev.index[(ev.anomaly_instance_id == r)]; ev.loc[j[1:], "tool_name"] = "kb_search"; ev.loc[j[0], "tool_name"] = "db_query"
def m_rate(ev, se, i): sid = se.session_id[se.is_anomalous_session == 1].iloc[0]; ev.loc[ev.session_id == sid, ["is_anomaly", "anomaly_type", "anomaly_instance_id"]] = [0, "", ""]; se.loc[se.session_id == sid, "is_anomalous_session"] = 0
tests = dict(duplicate_event_id=m_dup, timestamp_out_of_order=m_time, invalid_tool_ref=m_ref, agent_event_attributed_to_user=m_actor, normal_self_approval=m_selfappr,
             label_missing_on_event=m_label, label_in_train=m_trainlab, session_split_mismatch=m_split, flipped_decision=m_noappr, negative_value=m_neg,
             A4_loop_destroyed=m_a4, anomalous_session_unlabelled=m_rate)
print("clean:", run(lambda a, b, c: None))
for n, f in tests.items(): print(f"{n:34s} -> {sorted(run(f))}")
