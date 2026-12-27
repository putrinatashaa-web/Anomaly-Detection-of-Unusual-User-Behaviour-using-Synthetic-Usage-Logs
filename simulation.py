"""
simulation.py -- entity profiles, the event recorder and the NORMAL behaviour generator.

Hierarchy:  user -> session -> task (user submits) -> agent run (agent executes) -> tool calls / approvals
Actors:     user (session_start, task_submit, session_end), agent (agent_start, tool_call, approval_request),
            approver (approval_decision). Tools are passive resources: their outcome is recorded on the agent's tool_call row.
Every random draw for a session uses its own RNG seeded from (SEED, user, day, slot), so the normal base is
independent of anomaly injection order and identical across all injection-rate versions.
"""
import json
import numpy as np, pandas as pd
from datetime import timedelta
from synth_config import *

def rng_for(*key):
    return np.random.default_rng([SEED, *[int(k) for k in key]])

def day_start(day, hour=0.0):
    return START + timedelta(days=int(day), milliseconds=int(round(float(hour) * 3600000)))

def is_after_hours(ts):
    h = ts.hour + ts.minute / 60
    return ts.weekday() >= 5 or h < BUSINESS_HOURS[0] or h >= BUSINESS_HOURS[1]

def split_of_day(day):
    for s, (lo, hi) in SPLITS.items():
        if lo <= day < hi: return s
    raise ValueError(day)

def agents_available(dept):
    return [a for a, v in AGENTS.items() if v["dept"] == dept] + ["ALL-KnowledgeAssistant"]

# ------------------------------------------------------------------ users
def make_users():
    """50 users in 5 departments (v1 layout). Adds latent behavioural profiles (generator ground truth, NOT model features)."""
    rng = rng_for(0); rows = []; uid = 1
    for dept, n in DEPTS.items():
        for k in range(n):
            role = "manager" if k < 2 else ("admin" if dept == "IT Operations" and k < 4 else "staff")
            on_call = int(dept == "IT Operations" and role != "manager" and k < 7)
            activity = round(float(rng.gamma(4, 0.9)), 2)                       # v1 parameter, preserved
            role_f = {"manager": 0.7, "admin": 1.15, "staff": 1.0}[role]
            if on_call: p_ah = 0.08
            elif role == "manager": p_ah = 0.02
            elif role == "admin": p_ah = 0.03
            else: p_ah = float(rng.choice([0.004, 0.015, 0.04], p=[0.6, 0.3, 0.1]))
            p_wk = 0.15 if on_call else (float(rng.uniform(0.02, 0.08)) if rng.random() < 0.25 else 0.0)
            lam = float(np.clip(rng.lognormal(np.log(0.55), 0.45), 0.15, 2.0)) * {"manager": 0.6, "admin": 1.2, "staff": 1.0}[role]
            avail = agents_available(dept)
            aff = dict(zip(avail, rng.dirichlet(np.ones(len(avail)))))
            secondary = ""
            if rng.random() < 0.15:
                secondary = str(rng.choice([a for a, v in AGENTS.items() if v["dept"] not in (dept, "All")]))
                aff[secondary] = 0.07
                tot = sum(aff.values()); aff = {a: v / tot for a, v in aff.items()}
            rows.append(dict(
                user_id=f"U{uid:03d}", department=dept, role=role, on_call=on_call, activity_level=activity,
                hour_shift_h=round(float(np.clip(rng.normal(0, 0.8), -1.5, 1.5)), 2),
                p_after_hours=round(p_ah, 3), p_weekend_day=round(p_wk, 3), tasks_per_session_lambda=round(lam, 3),
                data_volume_scale=round(float(rng.lognormal(0, 0.25)), 3),
                activity_trend=round(float(rng.uniform(-0.2, 0.2)), 3),
                leave_start_day=int(rng.integers(0, N_DAYS - 6)) if rng.random() < 0.5 else -1,
                leave_length_days=int(rng.integers(2, 7)),
                secondary_agent=secondary, agent_affinity=json.dumps({a: round(float(v), 3) for a, v in aff.items()}),
                approver_reject_rate=round(float(rng.uniform(0.06, 0.18)), 3) if role == "manager" else np.nan,
                approver_speed_factor=round(float(rng.lognormal(0, 0.4)), 3) if role == "manager" else np.nan))
            rows[-1]["_role_f"] = role_f
            uid += 1
    df = pd.DataFrame(rows)
    return df.drop(columns="_role_f"), {r["user_id"]: r["_role_f"] for r in rows}

_CTX_PROF = [None]

class Ctx:
    """Read-only context shared by all generators."""
    def __init__(self):
        self.users, role_f = make_users()
        self.user_ids = list(self.users.user_id)
        self.idx = {u: i for i, u in enumerate(self.user_ids)}
        self.managers = {d: list(g.user_id[g.role == "manager"]) for d, g in self.users.groupby("department")}
        self.prof = {}
        for i, r in enumerate(self.users.itertuples()):
            rng = rng_for(5, i)
            self.prof[r.user_id] = dict(
                dept=r.department, role=r.role, on_call=bool(r.on_call), act=r.activity_level, shift=r.hour_shift_h,
                p_ah=r.p_after_hours, p_wk=r.p_weekend_day, lam=r.tasks_per_session_lambda, dscale=r.data_volume_scale,
                trend=r.activity_trend, leave=(r.leave_start_day, r.leave_length_days), secondary=r.secondary_agent,
                aff=json.loads(r.agent_affinity), lam_day=r.activity_level * role_f[r.user_id],
                reject=r.approver_reject_rate, speed=r.approver_speed_factor,
                tpref={(a, t): float(rng.lognormal(0, 0.4)) for a, v in AGENTS.items() for t in v["tasks"]})
        self.n_base = 0; self.perm = None; self.base_day_counts = {}; _CTX_PROF[0] = self.prof

DOW_F = {0: 1.15, 1: 1.05, 2: 1.0, 3: 1.0, 4: 0.8}

def sample_start_hour(rng, p, weekend=False, after=False):
    if after: return float(rng.uniform(19.0, 23.4) if p["on_call"] else rng.uniform(18.7, 23.0))
    if weekend: return float(rng.uniform(9.0, 17.0))
    while True:                                                                # rejection sampling: no clipping spike
        h = float(rng.choice([rng.normal(10, 1.3), rng.normal(15, 1.3)])) + p["shift"]
        if BUSINESS_HOURS[0] <= h <= BUSINESS_HOURS[1]: return h

# ------------------------------------------------------------------ event recorder
class Rec:
    """Builds the chronological event list of ONE session through explicit user / agent / approver actions."""
    def __init__(self, ctx, rng, sid_num, uid, start, lab_all=False):
        self.ctx, self.rng, self.sid_num, self.uid = ctx, rng, sid_num, uid
        self.sid = f"S{sid_num:05d}"; self.p = ctx.prof[uid]
        self.ts = start; self.ev = []; self.lab_all = lab_all; self.lab = False
        self.task_k = 0; self.run_k = 0; self.ap_k = 0
        self.task_id = self.run_id = self.agent = self.ttype = ""; self.run_calls = 0

    def tick(self, seconds):
        self.ts += timedelta(milliseconds=max(1, int(round(float(seconds) * 1000))))

    def add(self, etype, actor_type, actor_id, lab=False, in_session_only=False, **f):
        e = dict(timestamp=self.ts, session_id=self.sid, user_id=self.uid, event_type=etype, actor_type=actor_type,
                 actor_id=actor_id, agent_id="" if in_session_only else self.agent, task_id=self.task_id,
                 run_id=self.run_id, task_type=self.ttype, is_anomaly=int(lab or self.lab or self.lab_all))
        e.update(f); self.ev.append(e); return e

    # --- user actions
    def start(self): self.add("session_start", "user", self.uid, in_session_only=True, task_id="", run_id="", task_type="")
    def end(self):
        self.agent = ""; self.task_id = self.run_id = self.ttype = ""
        self.tick(self.rng.lognormal(3.0, 0.8)); self.add("session_end", "user", self.uid, in_session_only=True)
    def submit_task(self, agent, ttype, gap):
        self.tick(gap); self.task_k += 1; self.agent = agent; self.ttype = ttype; self.run_id = ""
        self.task_id = f"T{self.sid_num:05d}{self.task_k:03d}"
        self.add("task_submit", "user", self.uid)

    # --- agent actions
    def start_run(self, gap):
        self.tick(gap); self.run_k += 1; self.run_id = f"R{self.sid_num:05d}{self.run_k:03d}"; self.run_calls = 0
        self.add("agent_start", "agent", self.agent)

    def _approver(self):
        pool = [m for m in self.ctx.managers[AGENT_OWNER[self.agent]] if m != self.uid] or self.ctx.managers[AGENT_OWNER[self.agent]]
        return str(self.rng.choice(pool))

    def approval(self, tool, approver=None, decision=None, latency=None, decide_at=None, lab_req=False, lab_dec=False):
        r = self.rng; approver = approver or self._approver()
        ap = self.ctx.prof.get(approver, {}); speed = ap.get("speed") if ap.get("speed") == ap.get("speed") else 1.0
        rej = ap.get("reject") if ap.get("reject") == ap.get("reject") else 0.1
        self.ap_k += 1; apid = f"AP{self.sid_num:05d}{self.ap_k:02d}"
        req = self.add("approval_request", "agent", self.agent, lab=lab_req, tool_name=tool, tool_risk=TOOLS[tool][0],
                       action_type="approval", approval_required=1, approval_id=apid)
        if decide_at is not None: lat = max((decide_at - self.ts).total_seconds(), 3.0)
        elif latency is not None: lat = latency
        else:
            lat = float(np.clip(r.lognormal(np.log(240 * speed), 0.8), 8, 7200))
            if is_after_hours(self.ts): lat *= 3
        dec = decision or ("approved" if r.random() >= rej else "rejected")
        self.tick(lat)
        d = self.add("approval_decision", "approver", approver, lab=lab_dec, tool_name=tool, tool_risk=TOOLS[tool][0],
                     action_type="approval", approval_required=1, approval_id=apid, approval_decision=dec, approver_id=approver,
                     approval_latency_s=round((self.ts - req["timestamp"]).total_seconds(), 3))
        return dec

    def tool(self, tool, scale=1.0, status=None, dest=None, tok_growth=0.0, lab=False, kb=None, retry=True):
        r = self.rng; risk, action, appr, rmu, kmu, lmu = TOOLS[tool]
        if status is None:
            u = r.random(); status = "success"
            if u < P_ERR: status = str(r.choice(["error", "timeout"]))
            elif appr == 0 and risk == "medium" and u < P_ERR + P_BENIGN_DENY: status = "denied"
        recs = max(0, int(r.lognormal(rmu, 0.5) * scale * self.p["dscale"])) if action in ("read", "export") else max(1, int(r.lognormal(rmu, 0.3)))
        kbv = round(float(r.lognormal(kmu, 0.5) * max(scale, 1.0) * (self.p["dscale"] if action in ("read", "export") else 1)), 1)
        if kb is not None: kbv = round(float(kb), 1)
        lat = int(r.lognormal(lmu, 0.35) * (1 + 0.15 * np.log(max(scale, 1.0))))
        agent_tok = AGENTS[self.agent]["tok"]
        tin = int(r.lognormal(6.8, 0.4) * agent_tok * (1 + 0.06 * self.run_calls) * (1 + tok_growth))
        tout = int(r.lognormal(5.3, 0.5) * agent_tok)
        if dest is None:
            if action in ("send", "export"):
                p_ext = EXT_P.get((tool, self.agent), EXT_P.get((tool, "default"), 0.15))
                dest = "external" if r.random() < p_ext else "internal"
            else: dest = ""
        benign_denial = status == "denied" and not lab and retry
        if status != "success": recs, kbv = 0, 0.0
        self.run_calls += 1
        self.add("tool_call", "agent", self.agent, lab=lab, tool_name=tool, tool_risk=risk, action_type=action,
                 approval_required=appr, destination=dest, records_accessed=recs, data_kb=kbv, latency_ms=lat,
                 status=status, tokens_in=tin, tokens_out=tout)
        self.tick(lat / 1000)
        if benign_denial and r.random() < P_DENY_RETRY:                               # agent retries the same denied call 1-2 more times
            for _ in range(int(r.integers(1, 3))):
                self.tick(r.uniform(1, 4)); self.tool(tool, status="denied", retry=False)
        if retry and status in ("error", "timeout") and r.random() < P_RETRY:        # legitimate retry (v1 behaviour)
            self.tick(r.uniform(1, 4)); self.tool(tool, scale=scale, dest=dest, lab=lab, status="success", retry=False)
        return status

    def step(self, st):
        """Execute one workflow step. Returns False if the run must stop (approval rejected)."""
        r = self.rng; tool = st["tool"]
        self.tick(st["gap"] if st.get("gap") is not None else r.lognormal(1.8, 0.6))
        if TOOLS[tool][2] == 1 and not st.get("skip_approval"):
            dec = self.approval(tool, approver=st.get("approver"), decision=st.get("decision"), latency=st.get("latency"),
                                decide_at=st.get("decide_at"), lab_req=st.get("lab_req", False), lab_dec=st.get("lab_dec", False))
            if dec == "rejected" and not st.get("execute_anyway"): return False
            self.tick(r.uniform(2, 30) if dec == "rejected" else r.uniform(0.5, 2))
        self.tool(tool, scale=st.get("scale", 1.0), status=st.get("status"), dest=st.get("dest"),
                  tok_growth=st.get("tok_growth", 0.0), lab=st.get("lab_tool", False), kb=st.get("kb"), retry=st.get("retry", True))
        return True

    def run_plan(self, plan):
        for st in plan:
            if not self.step(st): return False
        return True

# ------------------------------------------------------------------ normal workflow generation
def pick_agent(rng, p, agent_filter=None, uid=None):
    names = [a for a in p["aff"] if agent_filter is None or agent_filter(a)]
    if not names: raise ValueError("no eligible agent for user within available agents")
    w = np.array([p["aff"][a] for a in names]); return str(names[rng.choice(len(names), p=w / w.sum())])

def pick_task(rng, p, agent, task_filter=None):
    items = [(t, w * p["tpref"][(agent, t)]) for t, (w, _) in AGENTS[agent]["tasks"].items() if task_filter is None or task_filter(agent, t)]
    if not items: raise ValueError("no eligible task type")
    w = np.array([x[1] for x in items]); return items[rng.choice(len(items), p=w / w.sum())][0]

def build_plan(rng, agent, ttype, dom, uid=None):
    """Ordered tool steps for one run. Includes v1-style optional steps/repeats plus benign hard negatives."""
    _, variants = AGENTS[agent]["tasks"][ttype]
    vp = np.array([v[0] for v in variants]); vi = int(rng.choice(len(variants), p=vp / vp.sum()))
    plan = []
    for tool, p, mx in variants[vi][1]:
        if rng.random() > p: continue
        for _ in range(int(rng.integers(1, mx + 1))):
            scale = 1.0
            if tool in ("db_query", "file_export") and dom >= 28 and rng.random() < 0.3: scale = float(rng.uniform(3, 8))   # v1 month-end
            elif TOOLS[tool][1] in ("read", "export") and rng.random() < P_BATCH: scale = float(rng.uniform(2, 5))          # benign batch job
            plan.append(dict(tool=tool, scale=scale))
    if rng.random() < P_BENIGN_EXTRA:
        plan.insert(int(rng.integers(0, len(plan) + 1)), dict(tool=str(rng.choice(BENIGN_EXTRA_TOOLS))))
    if uid is not None and AGENT_OWNER[agent] == "IT Operations" and _CTX_PROF[0][uid]["on_call"]:      # legitimate break-glass (on-call IT only)
        for st in plan:
            if TOOLS[st["tool"]][2] == 1 and rng.random() < P_BREAKGLASS:
                if st["tool"] == "runbook_execute": st["skip_approval"] = True                          # emergency execution, no prior approval
                else: st.update(approver=uid, decision="approved", latency=float(rng.uniform(5, 60)))   # emergency self-approval
    return plan

def think_gap(rng, think):
    return float(rng.lognormal(think[1], think[2])) if think[0] == "ln" else float(rng.uniform(think[1], think[2]))

def normal_session(ctx, rng, sid_num, uid, start, *, n_tasks=None, agent=None, task_filter=None, agent_filter=None,
                   think=("ln", 3.2, 0.6), hook=None, pre_end=None, lab_all=False, rerun_p=P_RERUN):
    """One user session containing >=1 tasks. `hook(rec, plan, agent, ttype, t, r_i)` may modify a run's plan (anomaly injection);
    `pre_end(rec)` may append events before session_end."""
    p = ctx.prof[uid]; rec = Rec(ctx, rng, sid_num, uid, start, lab_all); rec.start()
    if n_tasks is None: n_tasks = 1 + int(rng.poisson(p["lam"]))
    for t in range(n_tasks):
        ag = agent or pick_agent(rng, p, agent_filter)
        tt = pick_task(rng, p, ag, task_filter)
        rec.submit_task(ag, tt, think_gap(rng, think) if t > 0 else float(rng.lognormal(2.5, 0.5)))
        n_runs = 1
        if rng.random() < rerun_p:
            n_runs = 2
            while n_runs < 4 and rng.random() < P_RERUN_MORE: n_runs += 1
        for r_i in range(n_runs):
            rec.start_run(float(rng.uniform(0.4, 2.0)))
            plan = build_plan(rng, ag, tt, start.day, uid)
            if hook: plan = hook(rec, plan, ag, tt, t, r_i)
            rec.run_plan(plan)
    if pre_end: pre_end(rec)
    rec.end(); return rec

def finalize(rec):
    """Assign step numbers, stable event ids, parent_request_id, delta_t and event tokens."""
    ev = rec.ev; prev = None; sub = {}
    for i, e in enumerate(ev, 1):
        e["step_no"] = i; e["event_id"] = f"E{rec.sid_num:05d}{i:04d}"
        if e["event_type"] == "task_submit": sub[e["task_id"]] = e["event_id"]
    for e in ev:
        e["parent_request_id"] = "" if e["event_type"] in ("session_start", "session_end", "task_submit") else sub.get(e["task_id"], "")
        e["delta_t_s"] = 0.0 if prev is None else round((e["timestamp"] - prev).total_seconds(), 3); prev = e["timestamp"]
        et = e["event_type"]
        e["event_token"] = (f"tool_call_denied:{e['tool_name']}" if et == "tool_call" and e["status"] == "denied" else
                            f"tool_call:{e['tool_name']}" if et == "tool_call" else
                            f"approval_request:{e['tool_name']}" if et == "approval_request" else
                            f"approval_decision:{e['approval_decision']}" if et == "approval_decision" else et)
        e["split"] = split_of_day((rec.ev[0]["timestamp"] - START).days)
    return ev

# ------------------------------------------------------------------ normal base population
def schedule_base(ctx):
    """Session start times per user/day from each user's profile (volume, hours, weekends, leave, drift, after-hours)."""
    out = []
    for uid in ctx.user_ids:
        p = ctx.prof[uid]; ui = ctx.idx[uid]
        for day in range(N_DAYS):
            r = rng_for(2, ui, day); wk = (START + timedelta(days=day)).weekday()
            on_leave = p["leave"][0] >= 0 and p["leave"][0] <= day < p["leave"][0] + p["leave"][1]
            hours = []
            if wk >= 5:
                if r.random() < p["p_wk"]: hours = [sample_start_hour(r, p, weekend=True) for _ in range(1 + int(r.poisson(0.6)))]
            elif not on_leave:
                lam = p["lam_day"] * DOW_F[wk] * (1 + p["trend"] * (day - 30) / 30)
                n = int(r.poisson(max(lam, 0.05)))
                hours = [sample_start_hour(r, p, after=(r.random() < p["p_ah"])) for _ in range(n)]
            for k, h in enumerate(sorted(hours)): out.append((day_start(day, h), uid, day, k))
    out.sort(key=lambda x: (x[0], x[1]))
    return out

def build_base(ctx):
    """Returns list of (events, split) for all normal sessions. Session ids are random-looking but stable (no label leakage)."""
    sched = schedule_base(ctx); ctx.n_base = len(sched)
    ctx.perm = rng_for(1).permutation(ctx.n_base + 5000) + 1
    sessions = []
    for rank, (start, uid, day, k) in enumerate(sched):
        rng = rng_for(4, ctx.idx[uid], day, k)
        rec = normal_session(ctx, rng, int(ctx.perm[rank]), uid, start)
        sessions.append(finalize(rec))
        ctx.base_day_counts[(uid, day)] = ctx.base_day_counts.get((uid, day), 0) + 1
    return sessions
