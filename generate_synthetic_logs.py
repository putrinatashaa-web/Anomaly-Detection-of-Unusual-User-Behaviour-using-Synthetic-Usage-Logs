"""
generate_synthetic_logs.py  (v2)  -- builds ALL dataset versions.   Usage:  python generate_synthetic_logs.py [out_dir]
Pipeline: users/profiles -> normal base (identical in every version) -> pre-generated anomaly instances ->
nested rate-exact selection per evaluation split -> per-version events / sessions / instance tables -> validation -> summaries.
ALL DATA ARE SYNTHETIC; they do not represent real organisational activity.
"""
import os, sys, time
import numpy as np, pandas as pd
from synth_config import *
from simulation import Ctx, build_base, split_of_day
from anomaly_injection import pregenerate, schedule
from session_features import build_session_table, feature_dictionary
import validate_dataset as V

EVENT_COLS = ["event_id","timestamp","session_id","step_no","split","user_id","actor_type","actor_id","agent_id","task_id","run_id",
              "parent_request_id","event_type","event_token","task_type","tool_name","tool_risk","action_type","approval_required",
              "approval_id","approval_decision","approver_id","approval_latency_s","destination","records_accessed","data_kb",
              "latency_ms","status","tokens_in","tokens_out","delta_t_s","is_anomaly","anomaly_type","anomaly_instance_id"]
STR_COLS = ["agent_id","task_id","run_id","parent_request_id","task_type","tool_name","tool_risk","action_type","approval_id",
            "approval_decision","approver_id","destination","status","anomaly_type","anomaly_instance_id"]

def events_to_df(sessions):
    df = pd.DataFrame([e for s in sessions for e in s])
    for c in EVENT_COLS:
        if c not in df: df[c] = np.nan
    for c in STR_COLS: df[c] = df[c].fillna("")
    df["approval_required"] = df["approval_required"].fillna(0).astype(int)
    for c in ("step_no", "is_anomaly"): df[c] = df[c].astype(int)
    return df[EVENT_COLS]

def fmt_ts(df):
    df = df.copy(); df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str.slice(0, 23) + TZ; return df

def instance_table(selected):
    rows = []
    for i in selected:
        evs = [e for s in i.recs for e in s]; lab = [e for e in evs if e["is_anomaly"]]
        rows.append(dict(anomaly_instance_id=i.instance_id, anomaly_code=i.code, anomaly_type=NAME_OF[i.code], anomaly_family=FAMILY_OF[i.code],
                         split=i.split, severity=["low", "medium", "high"][i.sev], responsible_actor_type=ACTOR_TYPE_OF[i.code],
                         responsible_actor_id=i.actor_id, n_sessions=i.n_sessions, n_events=len(evs), n_labelled_events=len(lab),
                         first_event_time=min(e["timestamp"] for e in evs).strftime("%Y-%m-%dT%H:%M:%S.%f")[:23] + TZ))
    return pd.DataFrame(rows)

def agents_tables():
    a = pd.DataFrame([dict(agent_id=n, department=v["dept"], task_types=";".join(v["tasks"]), n_task_types=len(v["tasks"]),
                           tools_in_workflows=";".join(sorted(AGENT_TOOLSET[n])), approval_gated_tools=";".join(AGENT_APPROVAL_TOOLS[n]),
                           has_sensitive_task=int(AGENT_SENSITIVE[n]), token_multiplier=v["tok"]) for n, v in AGENTS.items()])
    w = []
    for n, v in AGENTS.items():
        for t, (tw, variants) in v["tasks"].items():
            for vi, (vp, tpl) in enumerate(variants):
                w.append(dict(agent_id=n, task_type=t, task_weight=tw, sensitive_task=int(TASK_SENSITIVE[(n, t)]), variant=vi, variant_prob=vp,
                              ordered_steps=" > ".join(f"{tool}(p={p},max={mx})" for tool, p, mx in tpl), expected_calls=round(EXPECTED_CALLS[(n, t)], 2)))
    tl = pd.DataFrame([dict(tool_name=n, risk=v[0], action=v[1], needs_approval=v[2]) for n, v in TOOLS.items()])
    return a, pd.DataFrame(w), tl

def main(out="out"):
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    ctx = Ctx(); base = build_base(ctx); pool = pregenerate(ctx)
    base_df = events_to_df(base); n_norm = {s: sum(1 for b in base if b[0]["split"] == s) for s in SPLITS}
    print(f"normal base: {len(base)} sessions, {len(base_df)} events ({time.time()-t0:.1f}s)")
    sel, checkpoints = {}, {}
    for s in EVAL_SPLITS: sel[s], checkpoints[s] = schedule(pool, s, n_norm[s], RATES)
    # static files
    ctx.users.to_csv(f"{out}/users.csv", index=False)
    a, w, tl = agents_tables(); a.to_csv(f"{out}/agents.csv", index=False); w.to_csv(f"{out}/agent_workflows.csv", index=False); tl.to_csv(f"{out}/tools.csv", index=False)
    TAXONOMY.to_csv(f"{out}/anomaly_taxonomy.csv", index=False); feature_dictionary().to_csv(f"{out}/feature_dictionary.csv", index=False)
    tr = base_df[base_df.split == "train"].event_token.value_counts(); cat = token_catalog()
    pd.DataFrame({"token": ["<PAD>", "<UNK>"] + cat, "token_id": range(len(cat) + 2), "train_count": [0, 0] + [int(tr.get(t, 0)) for t in cat]}).to_csv(f"{out}/event_vocabulary.csv", index=False)
    # versions
    summary, dist, val_rows, versions = [], [], [], {}
    for rate in RATES:
        tag = f"rate_{int(round(rate*100)):02d}pct"; chosen = [i for s in EVAL_SPLITS for i in sel[s][rate]]
        ev = events_to_df(base + [s for i in chosen for s in i.recs])
        ev = ev.sort_values(["timestamp", "session_id", "step_no"]).reset_index(drop=True); ev = fmt_ts(ev)
        inst = instance_table(chosen); sess = build_session_table(ev, ctx.users, inst)
        ev.to_csv(f"{out}/events_{tag}.csv", index=False); sess.to_csv(f"{out}/sessions_{tag}.csv", index=False); inst.to_csv(f"{out}/anomaly_instances_{tag}.csv", index=False)
        versions[tag] = (ev, sess, inst, rate)
        for sp in SPLITS:
            ss, ee = sess[sess.split == sp], ev[ev.split == sp]
            summary.append(dict(version=tag, nominal_rate=rate, split=sp, n_sessions=len(ss), n_normal_sessions=int((ss.is_anomalous_session == 0).sum()),
                                n_anomalous_sessions=int(ss.is_anomalous_session.sum()), session_anomaly_rate=round(ss.is_anomalous_session.mean(), 5),
                                n_events=len(ee), n_labelled_events=int(ee.is_anomaly.sum()), event_anomaly_rate=round(ee.is_anomaly.mean(), 5),
                                n_anomaly_instances=int((inst.split == sp).sum()) if len(inst) else 0, n_users=ss.user_id.nunique(),
                                date_from=ss.start_time.min()[:10], date_to=ss.start_time.max()[:10]))
        if len(inst):
            d = sess[sess.is_anomalous_session == 1].groupby(["split", "anomaly_code", "anomaly_type", "anomaly_family", "responsible_actor_type"]).agg(
                n_sessions=("session_id", "size"), n_labelled_events=("n_labelled_events", "sum")).reset_index()
            d["n_instances"] = d.apply(lambda r: int(((inst.split == r.split) & (inst.anomaly_code == r.anomaly_code)).sum()), axis=1)
            d.insert(0, "version", tag); d["nominal_rate"] = rate; dist.append(d)
        print(f"{tag}: {len(ev)} events, {len(sess)} sessions, {len(inst)} instances ({time.time()-t0:.1f}s)")
    pd.DataFrame(summary).to_csv(f"{out}/dataset_summary.csv", index=False)
    pd.concat(dist).to_csv(f"{out}/anomaly_distribution.csv", index=False)
    print("validating ..."); rep = V.validate_all(out, versions, ctx, n_norm, checkpoints)
    rep.to_csv(f"{out}/data_validation_report.csv", index=False)
    print(rep.groupby("status").size().to_dict(), f"total {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
