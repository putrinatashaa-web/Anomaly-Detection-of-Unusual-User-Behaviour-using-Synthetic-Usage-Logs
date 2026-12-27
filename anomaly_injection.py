"""
anomaly_injection.py -- 13 anomaly scenario generators and the nested, rate-exact scheduler.

Design (see README):
  * Anomalies are ADDED sessions; the normal base is never modified -> identical normal data in all four rate versions.
  * Anomalies exist only in validation/test. Training data is anomaly-free in every version.
  * The rate is defined per evaluation split:  anomalous sessions / all sessions in that split.
  * Instances are pre-generated once per (split, type, k) with their own RNG; a rate version selects a PREFIX of a fixed order
    (least-served-type-first, balanced by SESSIONS) -> the 1% set is contained in the 2% set, etc.
"""
import numpy as np
from datetime import timedelta
from synth_config import *
from simulation import *

N_SINGLE, N_MULTI, SLOT_W = 30, 8, 6          # pre-generated instances per (split,type); slots per instance
SENSITIVE_DEPTS = ["Finance", "HR", "Customer Service", "IT Operations"]

class Instance:
    def __init__(self, code, split, k, sev, recs, actor_id):
        self.code, self.split, self.k, self.sev, self.recs, self.actor_id = code, split, k, sev, recs, actor_id
        self.instance_id = f"AI-{split[:3].upper()}-{code}-{k:02d}"
        self.n_sessions = len(recs)

def slot_sids(ctx, split, code, k, n):
    base = ((EVAL_SPLITS.index(split) * len(CODES) + CODES.index(code)) * (N_SINGLE) + k) * SLOT_W
    return [int(ctx.perm[ctx.n_base + base + j]) for j in range(n)]

def pick_day(rng, split, weekend=False):
    lo, hi = SPLITS[split]
    cands = [d for d in range(lo, hi) if ((START + timedelta(days=d)).weekday() >= 5) == weekend]
    return int(rng.choice(cands))

def _uniform_user(ctx, rng, pred=lambda p: True):
    return str(rng.choice([u for u in ctx.user_ids if pred(ctx.prof[u])]))

def _ensure_approval_step(rng, plan, agent):
    idx = [i for i, s in enumerate(plan) if TOOLS[s["tool"]][2] == 1]
    if not idx:
        tool = str(rng.choice(AGENT_APPROVAL_TOOLS[agent])); pos = max(len(plan) - 1, 0)
        plan.insert(pos, dict(tool=tool)); idx = [pos]
    return idx

SENS_TASK = lambda a, t: TASK_SENSITIVE[(a, t)]
SENS_AGENT = lambda a: AGENT_SENSITIVE[a]
NONSENS = lambda a, t: not TASK_SENSITIVE[(a, t)]
LOGU = lambda rng, lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

# ------------------------------------------------------------------ user-associated
def gen_A1(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng, lambda p: p["p_ah"] <= 0.02 and p["p_wk"] == 0 and not p["on_call"])
    if sev == 0: day, hour = pick_day(rng, split, weekend=True), rng.uniform(9, 18.5)
    elif sev == 1: day, hour = pick_day(rng, split), rng.uniform(20.5, 23.6)
    else: day, hour = pick_day(rng, split), rng.uniform(0.5, 4.5)
    return [normal_session(ctx, rng, sids[0], uid, day_start(day, hour), lab_all=True)], uid

def gen_A2(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng); p = ctx.prof[uid]
    foreign = [a for a in AGENTS if AGENT_OWNER[a] not in (p["dept"], "All") and a != p["secondary"]]
    if sev == 0: cand, tf = [a for a in foreign if not SENS_AGENT(a)], None
    elif sev == 1: cand, tf = [a for a in foreign if SENS_AGENT(a)], NONSENS
    else: cand, tf = [a for a in foreign if SENS_AGENT(a)], SENS_TASK
    agent = str(rng.choice(cand)); day = pick_day(rng, split)
    rec = normal_session(ctx, rng, sids[0], uid, day_start(day, sample_start_hour(rng, p)), agent=agent, task_filter=tf,
                         n_tasks=int(rng.integers(1, 3)), lab_all=True, rerun_p=0.0)
    return [rec], uid

def gen_A3(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng); p = ctx.prof[uid]; cnt = int(rng.integers(*[(3, 6), (6, 11), (11, 21)][sev]))
    def pre_end(rec):
        own = AGENT_TOOLSET[rec.agent]
        hi = [t for t in APPROVAL_TOOLS if t not in own]; med = [t for t, v in TOOLS.items() if v[0] == "medium" and t not in own]
        for _ in range(cnt):
            tool = str(rng.choice(hi if (rng.random() < 0.7 or not med) else med))
            rec.tick(rng.uniform(0.5, 3)); rec.tool(tool, status="denied", lab=True, retry=False)
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), n_tasks=1, pre_end=pre_end, rerun_p=0.0)
    return [rec], uid                      # responsible actor reported as the agent in the labelled events (set by caller)

# ------------------------------------------------------------------ agent workflow
def gen_A4(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng); p = ctx.prof[uid]; L = int(rng.integers(*[(4, 9), (9, 21), (21, 41)][sev])); st = {"done": False}
    def hook(rec, plan, agent, tt, t, r_i):
        if st["done"]: return plan
        cand = [i for i, s in enumerate(plan) if TOOLS[s["tool"]][2] == 0] or list(range(len(plan)))
        i0 = int(rng.choice(cand)); tool = plan[i0]["tool"]; st["done"] = True
        loop = [dict(tool=tool, gap=float(rng.uniform(0.3, 1.5)), status="success" if rng.random() > 0.2 else "error", retry=False,
                     tok_growth=0.25 * j, lab_tool=True) for j in range(L)]
        return plan[:i0 + 1] + loop + plan[i0 + 1:]
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), hook=hook, n_tasks=1, rerun_p=0.0,
                         task_filter=lambda a, t: not TASK_SENSITIVE[(a, t)] or True)
    return [rec], uid

def gen_A5(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng); p = ctx.prof[uid]; st = {"done": False}
    def hook(rec, plan, agent, tt, t, r_i):
        if st["done"]: return plan
        own = AGENT_TOOLSET[agent]; roam = [x for x in ROAM_TOOLS if x not in own]
        seq = [str(x) for x in rng.choice(roam, size=min([1, 2, 3][sev], len(roam)), replace=False)]
        if sev == 2 and "web_search" not in own: seq = ["web_search"] + seq
        sink = "email_send" if rng.random() < 0.7 else "file_export"
        steps = [dict(tool=x, gap=float(rng.uniform(1, 4)), lab_tool=True) for x in seq] + \
                [dict(tool=sink, gap=float(rng.uniform(1, 4)), dest="external", lab_tool=True)]
        pos = int(rng.integers(1, len(plan) + 1)) if len(plan) > 1 else len(plan); st["done"] = True
        return plan[:pos] + steps + plan[pos:]
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), hook=hook, n_tasks=1, rerun_p=0.0)
    return [rec], uid

def gen_A6(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng); p = ctx.prof[uid]; lo, hi = [(3.5, 6), (6, 12), (12, 25)][sev]; scale = LOGU(rng, lo, hi)
    def pre_end(rec):
        own = AGENT_TOOLSET[rec.agent]; reads = [t for t in BULK_READ_TOOLS if t in own] or ["db_query"]
        rt = str(rng.choice(reads)); sink = "file_export" if "file_export" in own else "email_send"
        rec.tick(rng.uniform(1, 5)); rec.tool(rt, scale=scale, status="success", lab=True, retry=False)
        read_kb = rec.ev[-1]["data_kb"]
        rec.tick(rng.uniform(1, 5)); rec.tool(sink, scale=scale, status="success", dest="external", kb=read_kb * rng.uniform(0.5, 1.0), lab=True, retry=False)
        if sev >= 1 and sink != "email_send":
            rec.tick(rng.uniform(1, 4)); rec.tool("email_send", status="success", dest="external", kb=read_kb * rng.uniform(0.5, 1.0), lab=True, retry=False)
    agent_ok = lambda a: bool({"email_send", "file_export"} & AGENT_TOOLSET[a])
    af = agent_ok if any(agent_ok(a) for a in p["aff"]) else None        # IT users: sink falls back to (out-of-set) email_send
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), n_tasks=1, pre_end=pre_end,
                         agent_filter=af, rerun_p=0.0)
    return [rec], uid

def gen_B3(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng); p = ctx.prof[uid]
    R = int(rng.integers(*[(4, 8), (8, 14), (14, 23)][sev])); n_t = 1 if R < 6 else int(rng.integers(1, 3))
    per = [R // n_t + (1 if i < R % n_t else 0) for i in range(n_t)]
    day = pick_day(rng, split); rec = Rec(ctx, rng, sids[0], uid, day_start(day, sample_start_hour(rng, p))); rec.start()
    for t in range(n_t):
        ag = pick_agent(rng, p); tt = pick_task(rng, p, ag, NONSENS)
        rec.submit_task(ag, tt, float(rng.lognormal(2.5, 0.5)) if t == 0 else think_gap(rng, ("ln", 3.2, 0.6)))
        for r_i in range(per[t]):
            rec.lab = r_i > 0                                           # re-activations are the anomalous events
            rec.start_run(float(rng.uniform(0.5, 4)) if r_i > 0 else float(rng.uniform(0.4, 2)))
            rec.run_plan(build_plan(rng, ag, tt, rec.ts.day))
        rec.lab = False
    rec.end(); return [rec], uid

def gen_B4(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng); p = ctx.prof[uid]; st = {"done": False}
    mult = [rng.uniform(1.8, 2.5), rng.uniform(3, 4.5), rng.uniform(5, 8)][sev]; min_total = [8, 12, 16][sev]
    def hook(rec, plan, agent, tt, t, r_i):
        if st["done"]: return plan
        st["done"] = True; E = EXPECTED_CALLS[(agent, tt)]
        n_extra = max(int(round(E * mult)) - len(plan), min_total - len(plan), 3)
        own = sorted(x for x in AGENT_TOOLSET[agent] if TOOLS[x][2] == 0)
        for _ in range(50):
            extra = [dict(tool=str(rng.choice(own)), lab_tool=True) for _ in range(n_extra)]
            slots = sorted(rng.choice(len(plan) + n_extra, size=len(plan), replace=False)) if plan else []
            merged, bi, ei = [], 0, 0
            for pos in range(len(plan) + n_extra):
                if bi < len(plan) and pos == slots[bi]: merged.append(plan[bi]); bi += 1
                else: merged.append(extra[ei]); ei += 1
            run = mx = 1
            for a, b in zip(merged, merged[1:]):
                run = run + 1 if a["tool"] == b["tool"] else 1; mx = max(mx, run)
            if mx <= 4: return merged
        return merged
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), hook=hook, n_tasks=1, rerun_p=0.0,
                         task_filter=NONSENS)
    return [rec], uid

# ------------------------------------------------------------------ approval workflow
def _sens_user(ctx, rng, role=None):      # on-call IT staff excluded: break-glass makes bypass/self-approval legitimate for them
    return _uniform_user(ctx, rng, lambda p: p["dept"] in SENSITIVE_DEPTS and not p["on_call"] and (role is None or p["role"] == role))

def gen_A7(ctx, rng, split, sev, sids):
    uid = _sens_user(ctx, rng); p = ctx.prof[uid]; st = {"done": False}
    def hook(rec, plan, agent, tt, t, r_i):
        if st["done"]: return plan
        st["done"] = True; idx = _ensure_approval_step(rng, plan, agent)
        if sev == 0: plan[idx[0]].update(skip_approval=True, lab_tool=True)
        elif sev == 1: plan[idx[0]].update(decision="rejected", execute_anyway=True, lab_tool=True)
        else:
            for i in idx: plan[i].update(skip_approval=True, lab_tool=True)
            dup = dict(plan[idx[-1]]); plan.insert(idx[-1] + 1, dup)
        return plan
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), hook=hook, n_tasks=1, rerun_p=0.0,
                         task_filter=SENS_TASK, agent_filter=SENS_AGENT)
    return [rec], uid

def gen_A8(ctx, rng, split, sev, sids):
    # severity: 0 = a manager self-approves; 1 = non-IT staff; 2 = IT staff (not on call)
    pool = lambda p: p["dept"] in SENSITIVE_DEPTS and not p["on_call"] and ((p["role"] == "manager") if sev == 0 else
                                                                         (p["role"] == "staff" and (p["dept"] != "IT Operations") == (sev == 1)))
    uid = _uniform_user(ctx, rng, pool); p = ctx.prof[uid]; st = {"done": False}
    def hook(rec, plan, agent, tt, t, r_i):
        if st["done"]: return plan
        st["done"] = True; i = _ensure_approval_step(rng, plan, agent)[0]
        plan[i].update(approver=uid, decision="approved", latency=float(rng.uniform(5, 60)), lab_dec=True); return plan
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), hook=hook, n_tasks=1, rerun_p=0.0,
                         task_filter=SENS_TASK, agent_filter=SENS_AGENT)
    return [rec], uid

def gen_A9(ctx, rng, split, sev, sids):
    dept = str(rng.choice(SENSITIVE_DEPTS)); approver = str(rng.choice(ctx.managers[dept]))
    n = [4, 5, 5][sev]; gap_lo, gap_hi = [(5, 8), (3, 5), (1.5, 3)][sev]
    reqs = [str(u) for u in rng.choice([u for u in ctx.user_ids if ctx.prof[u]["dept"] == dept and u != approver], size=n, replace=False)]
    d0 = day_start(pick_day(rng, split), rng.uniform(9.5, 16.0)); recs = []; D = d0
    for j, u in enumerate(reqs):
        D = D + timedelta(milliseconds=int(rng.uniform(gap_lo, gap_hi) * 1000)) if j else D
        st = {"done": False, "D": D}
        def hook(rec, plan, agent, tt, t, r_i, st=st):
            if st["done"]: return plan
            st["done"] = True; i = _ensure_approval_step(rng, plan, agent)[0]
            plan[i].update(approver=approver, decision="approved", decide_at=st["D"], lab_dec=True); return plan
        start = D - timedelta(seconds=float(rng.uniform(200, 500)))
        recs.append(normal_session(ctx, rng, sids[j], u, start, hook=hook, n_tasks=1, rerun_p=0.0, task_filter=SENS_TASK,
                                   agent_filter=lambda a: SENS_AGENT(a) and AGENT_OWNER[a] == dept))
    return recs, approver

# ------------------------------------------------------------------ surges
def gen_B1(ctx, rng, split, sev, sids):
    uid = _uniform_user(ctx, rng, lambda p: p["lam"] <= 1.3); p = ctx.prof[uid]; n = int(rng.integers(*[(6, 11), (11, 18), (18, 29)][sev]))
    rec = normal_session(ctx, rng, sids[0], uid, day_start(pick_day(rng, split), sample_start_hour(rng, p)), n_tasks=n,
                         task_filter=NONSENS, think=("u", 1, 5), lab_all=True, rerun_p=0.0)
    return [rec], uid

def gen_B2(ctx, rng, split, sev, sids):
    k = [3, 4, 5][sev]; uid = _uniform_user(ctx, rng, lambda p: p["lam_day"] <= k / 1.5); p = ctx.prof[uid]
    day = pick_day(rng, split); hours = sorted(sample_start_hour(rng, p) for _ in range(k))
    return [normal_session(ctx, rng, sids[j], uid, day_start(day, h), lab_all=True) for j, h in enumerate(hours)], uid

GENERATORS = dict(A1=gen_A1, A2=gen_A2, A3=gen_A3, A4=gen_A4, A5=gen_A5, A6=gen_A6, A7=gen_A7, A8=gen_A8, A9=gen_A9,
                  B1=gen_B1, B2=gen_B2, B3=gen_B3, B4=gen_B4)
AGENT_ACTOR_CODES = {"A3", "A4", "A5", "A6", "A7", "B3", "B4"}

def make_instance(ctx, split, code, k):
    ti = CODES.index(code); sev = (k + ti) % 3
    sids = slot_sids(ctx, split, code, k, SLOT_W)
    for attempt in range(25):          # deterministic retries: an injection point may fall after a rejected approval (run aborted)
        rng = rng_for(3, EVAL_SPLITS.index(split), ti, k, attempt)
        recs, actor = GENERATORS[code](ctx, rng, split, sev, sids)
        if all(any(e["is_anomaly"] for e in r.ev) for r in recs): break
    else: raise RuntimeError(f"could not realise {code} {split} {k}")
    if code in AGENT_ACTOR_CODES:                                   # responsible actor = the agent that produced the labelled events
        lab_agents = [e["agent_id"] for r in recs for e in r.ev if e["is_anomaly"] and e["agent_id"]]
        actor = max(sorted(set(lab_agents)), key=lab_agents.count)      # sorted: deterministic tie-break
    inst = Instance(code, split, k, sev, [finalize(r) for r in recs], actor)
    for ev in inst.recs:
        for e in ev:
            if e["is_anomaly"]: e["anomaly_type"] = NAME_OF[code]; e["anomaly_instance_id"] = inst.instance_id
    return inst

def pregenerate(ctx):
    pool = {}
    for split in EVAL_SPLITS:
        for code in CODES:
            m = N_MULTI if code in MULTI_SESSION else N_SINGLE
            pool[(split, code)] = [make_instance(ctx, split, code, k) for k in range(m)]
    return pool

def schedule(pool, split, n_norm, rates):
    """Nested, session-balanced, rate-exact selection. Returns {rate: [Instance]} (each a prefix of one fixed order)."""
    checkpoints = [int(round(r * n_norm / (1 - r))) for r in rates]            # anomalous sessions so that anomalies/(normal+anomalies)=rate
    singles = [c for c in CODES if c not in MULTI_SESSION]
    r = rng_for(6, EVAL_SPLITS.index(split)); sh = [str(x) for x in r.permutation(singles)]
    tie = (["B2"] + sh + ["A9"]) if split == "validation" else (["A9"] + sh + ["B2"])
    ptr = {c: 0 for c in CODES}; cum = {c: 0 for c in CODES}; order = []; total = 0; cuts = []
    for T in checkpoints:
        while total < T:
            cands = [c for c in CODES if ptr[c] < len(pool[(split, c)]) and pool[(split, c)][ptr[c]].n_sessions <= T - total]
            c = min(cands, key=lambda c: (cum[c], tie.index(c)))
            inst = pool[(split, c)][ptr[c]]; ptr[c] += 1; cum[c] += inst.n_sessions; total += inst.n_sessions; order.append(inst)
        cuts.append(len(order))
    return {rate: order[:cut] for rate, cut in zip(rates, cuts)}, checkpoints
