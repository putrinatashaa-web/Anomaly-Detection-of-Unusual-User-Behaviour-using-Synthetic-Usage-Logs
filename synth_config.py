"""
synth_config.py -- constants, entity definitions, workflow templates and anomaly taxonomy.
ALL DATA PRODUCED BY THIS PACKAGE ARE SYNTHETIC.
"""
from datetime import datetime
import pandas as pd

# ------------------------------------------------------------------ global configuration (preserved from v1)
SEED = 2026
START = datetime(2026, 8, 3)                      # Monday 00:00, Malaysian local time (UTC+8)
N_DAYS = 60
TZ = "+08:00"
RATES = [0.01, 0.02, 0.05, 0.10]                  # share of sessions that are anomalous, per evaluation split
SPLITS = {"train": (0, 36), "validation": (36, 48), "test": (48, 60)}   # day-index ranges [lo, hi)
EVAL_SPLITS = ["validation", "test"]
BUSINESS_HOURS = (7.5, 18.5)                      # local time; outside this window (or weekend) = after-hours

DEPTS = {"Finance": 10, "HR": 8, "Customer Service": 14, "IT Operations": 10, "Sales": 8}

# ------------------------------------------------------------------ tools (24, unchanged from v1)
# name: (risk, action, needs_approval, records lognormal mu, kb mu, latency mu [ms])
TOOLS = {
    "kb_search":          ("low", "read", 0, 1.5, 3.0, 6.0),
    "doc_extract":        ("low", "read", 0, 0.7, 4.5, 7.0),
    "doc_summarize":      ("low", "read", 0, 0.5, 3.5, 7.4),
    "web_search":         ("low", "read", 0, 1.8, 3.2, 6.8),
    "erp_read":           ("low", "read", 0, 2.0, 3.5, 6.2),
    "db_query":           ("medium", "read", 0, 3.5, 5.0, 6.5),
    "crm_read":           ("low", "read", 0, 1.6, 3.0, 5.9),
    "crm_update":         ("medium", "write", 0, 0.3, 1.5, 6.0),
    "ticket_read":        ("low", "read", 0, 0.8, 2.5, 5.6),
    "ticket_update":      ("medium", "write", 0, 0.2, 1.2, 5.8),
    "hr_db_read":         ("medium", "read", 0, 1.0, 2.8, 6.0),
    "hr_db_update":       ("high", "write", 1, 0.2, 1.2, 6.1),
    "account_provision":  ("high", "write", 1, 0.1, 1.0, 6.9),
    "erp_payment_create": ("high", "write", 1, 0.1, 1.0, 6.6),
    "refund_issue":       ("high", "write", 1, 0.1, 0.8, 6.4),
    "iam_read":           ("medium", "read", 0, 0.9, 2.5, 5.9),
    "iam_update":         ("high", "write", 1, 0.1, 0.9, 6.3),
    "monitor_query":      ("low", "read", 0, 2.2, 4.0, 6.4),
    "log_search":         ("low", "read", 0, 2.8, 4.8, 6.9),
    "runbook_execute":    ("high", "execute", 1, 0.1, 1.5, 8.0),
    "report_generate":    ("low", "write", 0, 1.0, 5.0, 8.3),
    "file_export":        ("medium", "export", 0, 2.5, 5.5, 7.0),
    "email_send":         ("medium", "send", 0, 0.1, 2.0, 6.2),
    "calendar_create":    ("low", "write", 0, 0.1, 0.5, 5.5),
}
APPROVAL_TOOLS = [t for t, v in TOOLS.items() if v[2] == 1]

# ------------------------------------------------------------------ agents: task types and workflow variants
# agent -> dict(dept, tok = token-usage multiplier, tasks = {task_type: (weight, [(variant_prob, [(tool, p_include, max_repeat)])])})
# The first variant of each v1 agent is the v1 template; extra variants / task types add legitimate behavioural diversity.
def _a(dept, tok, tasks): return dict(dept=dept, tok=tok, tasks=tasks)
AGENTS = {
    "FIN-InvoiceAgent": _a("Finance", 1.15, {
        "invoice_processing": (0.7, [(0.8, [("doc_extract",1,1),("erp_read",1,2),("erp_payment_create",0.8,1),("email_send",0.7,1)]),
                                     (0.2, [("doc_extract",1,1),("erp_read",1,2),("db_query",1,1),("erp_payment_create",0.8,1),("email_send",0.7,1)])]),
        "invoice_query":      (0.3, [(1.0, [("erp_read",1,3),("doc_summarize",0.5,1)])])}),
    "FIN-ReportAgent": _a("Finance", 1.4, {
        "monthly_report":  (0.5, [(1.0, [("erp_read",1,2),("db_query",1,2),("report_generate",1,1),("file_export",0.6,1)])]),
        "adhoc_analysis":  (0.5, [(0.85, [("db_query",1,3),("report_generate",0.8,1),("email_send",0.3,1)]),
                                  (0.15, [("db_query",1,3),("erp_read",1,2),("report_generate",1,1)])])}),
    "HR-OnboardingAgent": _a("HR", 1.0, {
        "onboarding":      (0.6, [(1.0, [("hr_db_read",1,1),("hr_db_update",0.9,1),("account_provision",0.6,1),("email_send",0.8,1),("calendar_create",0.4,1)])]),
        "employee_lookup": (0.4, [(1.0, [("hr_db_read",1,2),("email_send",0.3,1)])])}),
    "HR-PolicyAssistant": _a("HR", 0.9, {
        "policy_question": (1.0, [(0.85, [("kb_search",1,3),("doc_summarize",0.7,1)]),
                                  (0.15, [("kb_search",2,4),("doc_extract",0.5,1),("doc_summarize",1,1)])])}),
    "CS-TriageAgent": _a("Customer Service", 1.0, {
        "ticket_triage":    (0.8, [(1.0, [("ticket_read",1,1),("kb_search",1,2),("ticket_update",1,1),("email_send",0.6,1)])]),
        "ticket_escalation":(0.2, [(1.0, [("ticket_read",1,1),("crm_read",1,1),("ticket_update",1,1),("email_send",1,1)])])}),
    "CS-RefundAgent": _a("Customer Service", 1.0, {
        "refund_request": (0.85, [(1.0, [("ticket_read",1,1),("crm_read",1,1),("refund_issue",0.85,1),("ticket_update",1,1)])]),
        "refund_status":  (0.15, [(1.0, [("ticket_read",1,1),("crm_read",1,1)])])}),
    "IT-IncidentAgent": _a("IT Operations", 1.2, {
        "incident_response":   (0.6, [(1.0, [("monitor_query",1,2),("log_search",1,3),("runbook_execute",0.5,1),("ticket_update",1,1)])]),
        "log_investigation":   (0.4, [(1.0, [("log_search",1,4),("monitor_query",0.6,2),("ticket_update",0.5,1)])])}),
    "IT-AccessAgent": _a("IT Operations", 1.0, {
        "access_request": (0.7, [(1.0, [("ticket_read",1,1),("iam_read",1,1),("iam_update",0.8,1),("ticket_update",1,1)])]),
        "access_audit":   (0.3, [(1.0, [("iam_read",1,3),("report_generate",0.5,1)])])}),
    "SALES-CRMAgent": _a("Sales", 1.0, {
        "crm_update_task": (0.6, [(1.0, [("crm_read",1,2),("crm_update",0.9,1),("calendar_create",0.5,1),("email_send",0.7,1)])]),
        "pipeline_review": (0.4, [(1.0, [("crm_read",1,3),("report_generate",0.4,1)])])}),
    "ALL-KnowledgeAssistant": _a("All", 0.9, {
        "knowledge_query": (1.0, [(1.0, [("kb_search",1,3),("web_search",0.3,1),("doc_summarize",0.6,1)])])}),
}

# ------------------------------------------------------------------ derived lookups
AGENT_OWNER = {a: v["dept"] for a, v in AGENTS.items()}
AGENT_TOOLSET = {a: {t for _, vs in v["tasks"].values() for _, tpl in vs for t, _, _ in tpl} for a, v in AGENTS.items()}
AGENT_APPROVAL_TOOLS = {a: sorted(s & set(APPROVAL_TOOLS)) for a, s in AGENT_TOOLSET.items()}

def _task_sensitive(agent, ttype):
    """A task type is 'sensitive' if a normal run is likely (p>=0.5) to contain an approval-gated tool."""
    return any(p >= 0.5 and TOOLS[t][2] == 1 for _, vs in [AGENTS[agent]["tasks"][ttype]] for _, tpl in vs for t, p, _ in tpl)
TASK_SENSITIVE = {(a, t): _task_sensitive(a, t) for a, v in AGENTS.items() for t in v["tasks"]}
AGENT_SENSITIVE = {a: any(TASK_SENSITIVE[(a, t)] for t in v["tasks"]) for a, v in AGENTS.items()}

def _expected_calls(agent, ttype):
    w, variants = AGENTS[agent]["tasks"][ttype]
    return sum(vp * sum(p * (1 + mx) / 2 for _, p, mx in tpl) for vp, tpl in variants)
EXPECTED_CALLS = {(a, t): _expected_calls(a, t) for a, v in AGENTS.items() for t in v["tasks"]}

# ------------------------------------------------------------------ normal-behaviour parameters (hard negatives)
P_ERR = 0.03              # tool error/timeout (v1: 3%)
P_RETRY = 0.70            # retry after error (v1: 70%)
P_BENIGN_DENY = 0.004     # isolated legitimate 403 on a medium-risk, non-gated tool
P_BENIGN_EXTRA = 0.02     # legitimate extra low-risk tool inserted into a workflow
P_BATCH = 0.01            # legitimate batch job: 2-5x data volume
P_RERUN = 0.03            # legitimate manual re-run of a task (second agent run); 15% chance of each further re-run (max 4 runs)
P_RERUN_MORE = 0.15
P_DENY_RETRY = 0.35       # after a benign denial the agent retries the same call 1-2 more times with this probability
P_BREAKGLASS = 0.10       # on-call IT staff: emergency runbook execution without prior approval / emergency self-approved iam_update
BENIGN_EXTRA_TOOLS = ["kb_search", "doc_summarize", "ticket_read", "calendar_create"]
EXT_P = {  # probability that a send/export goes to an external destination
    ("email_send", "FIN-InvoiceAgent"): 0.40, ("email_send", "CS-TriageAgent"): 0.60, ("email_send", "SALES-CRMAgent"): 0.50,
    ("email_send", "HR-OnboardingAgent"): 0.05, ("email_send", "default"): 0.10, ("file_export", "default"): 0.10}

# tools used by anomaly generators
ROAM_TOOLS = ["crm_read", "hr_db_read", "iam_read", "db_query", "erp_read", "ticket_read", "log_search", "monitor_query", "doc_extract"]
BULK_READ_TOOLS = ["db_query", "erp_read", "crm_read", "hr_db_read", "log_search", "monitor_query"]

# ------------------------------------------------------------------ anomaly taxonomy (13 scenarios)
TAXONOMY = pd.DataFrame([
 # code, name, v1 status, family, responsible actor, pattern, label scope, description, how generated, why unusual, fields affected
 ("A1","off_hours_access","refined (v1 A1)","user_associated","user","contextual","all events of session",
  "A user with no regular off-hours pattern starts a session at night, late evening or on a weekend.",
  "Fresh normal-shaped session for a user with p_after_hours<=0.02, no weekend activity and no on-call duty; start time drawn by severity: 0=weekend daytime, 1=weekday 20:30-23:36, 2=weekday 00:30-04:30.",
  "Normal for the platform population (on-call/after-hours users exist) but unusual relative to this user's own history.",
  "timestamp, session start hour, is_after_hours, approval_latency_s"),
 ("A2","cross_department_agent_use","refined (v1 A2)","user_associated","user","contextual","all events of session",
  "User runs an agent owned by another department that is not the user's registered secondary agent.",
  "Fresh session using a foreign agent; severity 0=agent without gated tools, 1=agent with gated tools but read-only task, 2=sensitive task type with approval-gated tools.",
  "Agent/department mismatch; unusual for the user's own agent-usage history even if the tool calls themselves look normal.",
  "agent_id, task_type, tool_name, approver_id"),
 ("A3","permission_probing","refined (v1 A3)","user_associated","agent (acting inside user task)","collective","denied tool-call events",
  "Burst of denied (403) calls to tools outside the agent's permitted set, within seconds.",
  "Normal 1-task session, then 3-5 / 6-10 / 11-20 denied calls (>=2 distinct tools) (by severity), each launched 0.5-3 s after the previous call returned to approval-gated and medium-risk tools outside the agent's tool set.",
  "Normal sessions have rare benign denials (0.4% per eligible call, sometimes retried 1-2x on the SAME tool); probing hits several different, mostly gated tools.",
  "tool_name, status, records_accessed, timestamp gaps"),
 ("A4","agent_tool_loop","retained (v1 A4)","agent_workflow","agent","collective / sequence","repeated loop events",
  "Agent calls the same tool repeatedly in quick succession with growing token use (runaway execution).",
  "4-8 / 9-20 / 21-40 repeats (by severity) of one non-gated tool inserted mid-run, 0.3-1.5 s apart, 20% errors, tokens_in growing 25% per repetition.",
  "Legitimate runs repeat a tool up to ~4 times at normal pace (6 s gaps); loops are fast (0.3-1.5 s), token-escalating and, at higher severity, much longer. Severity 0 overlaps the normal tail on count and is distinguished by pace/tokens.",
  "tool_name, status, tokens_in, delta_t_s"),
 ("A5","unusual_tool_sequence","refined (v1 A5)","agent_workflow","agent","sequence","injected out-of-pattern events",
  "Agent calls tools outside its normal tool set, then performs an external send/export (prompt-injection-like pattern).",
  "1 / 2 / 3 (+web_search) out-of-set read tools followed by an external email_send or file_export inserted into an otherwise normal run.",
  "The (agent, tool) transitions are rare or unseen in history and end in an external destination; individual calls are low/medium risk.",
  "tool_name, destination, event order"),
 ("A6","data_exfiltration","refined (v1 A6)","agent_workflow","agent","sequence + contextual","bulk read + external sink events",
  "Bulk read followed by an external export/send whose volume is far above the tool's normal volume.",
  "Read tool with record/size multiplier log-uniform 3.5-6 / 6-12 / 12-25x, then external file_export or email_send (+ external email at severity>=1). Overlaps benign month-end (3-8x) and batch jobs (2-5x).",
  "Volume exceeds the tool's normal range AND leaves the organisation; either alone occurs legitimately.",
  "records_accessed, data_kb, destination"),
 ("A7","approval_bypass","retained (v1 A7)","approval_workflow","agent","sequence","bypassing tool-call events",
  "An approval-gated tool is executed without approval, or after the approval was rejected.",
  "Severity 0=gated call with no approval request; 1=executed 2-30 s after a rejection; 2=two or more gated executions without approval. Users on IT on-call duty are excluded (they have legitimate break-glass execution of runbook_execute).",
  "Policy requires an approved decision in the same run before any gated tool executes; the only normal exception is on-call break-glass.",
  "tool_name, approval_required, absence/rejection of approval events"),
 ("A8","self_approval","retained (v1 A8)","approval_workflow","approver (= requesting user)","contextual","approval-decision event",
  "The approver of a request is the same person who submitted the task.",
  "Sensitive task whose approval decision is made by the requesting user (severity 0 = manager, 1 = non-IT staff, 2 = IT staff not on call) within 5-60 s. On-call IT staff are excluded (break-glass self-approval of iam_update is legitimate for them).",
  "Separation-of-duties violation; approver normally a different manager of the owning department.",
  "approver_id, actor_id, approval_latency_s"),
 ("A9","rubber_stamp_approval","refined (v1 A9)","approval_workflow","approver","collective","approval-decision events in the burst",
  "One approver approves 4-5 requests from different users within seconds.",
  "4-5 new sessions of different users in one department, each with an approval request; the same manager approves all in 1.5-8 s intervals. Label is on the approver's decisions; the requesters are not the responsible actor.",
  "Normal approvals take minutes and rarely cluster; very fast, bulk approvals suggest no review.",
  "approver_id, approval_latency_s, decision timestamps across sessions"),
 ("B1","task_initiation_surge","new","user_associated","user","collective","all events of session",
  "User submits an unusually large number of tasks inside one session.",
  "6-10 / 11-17 / 18-28 tasks (by severity), 1-5 s apart, non-sensitive task types, for users whose normal tasks-per-session rate is low (lambda<=1.3).",
  "Normal sessions hold 1-4 tasks (max 7 for the heaviest users); relative to the light user's own baseline (~2 tasks) the burst is >=2x and its pace (1-5 s between submissions) is atypical.",
  "task_submit events, task_id count, session duration"),
 ("B2","session_frequency_surge","new","user_associated","user","collective","all events of the added sessions",
  "User opens far more sessions than usual on one day.",
  "3 / 4 / 5 additional normal-shaped sessions on one weekday for a low-baseline user (daily baseline <= k/1.5), giving a daily total >= ~2.5x baseline.",
  "Daily session count far above the user's own historical daily mean.",
  "session_id count per user-day, timestamps"),
 ("B3","agent_run_fanout","new","agent_workflow","agent (in user session)","collective","re-activation runs",
  "Same agent is re-activated many times for the same task(s) inside one session.",
  "1-2 non-sensitive tasks re-run until the session has 4-7 / 8-13 / 14-22 agent runs (one task re-run >=3 times); re-runs 0.5-4 s apart.",
  "Normal tasks have one run (3% have a manual second run; 0.45% a third; 0.07% a fourth).",
  "run_id count, agent_start events per task_id"),
 ("B4","tool_call_volume_spike","new","agent_workflow","agent","contextual","excess tool-call events",
  "One agent run makes far more tool calls than that agent/task type normally does, using diverse tools (no repeat run beyond the normal maximum of 4).",
  "Run extended to 1.8-2.5x / 3-4.5x / 5-8x the expected calls (min 8 / 12 / 16 calls) by interleaving extra calls from the agent's own non-gated tool set, no run of more than 4 identical calls (inside the normal range).",
  "Calls per run far above the (agent, task_type) baseline; distinct from A4 which is identical repetition.",
  "tool_call count per run_id, tool diversity"),
], columns=["anomaly_code","anomaly_type","status_vs_v1","family","responsible_actor","pattern_type","labelled_events",
            "description","how_generated","why_unusual","event_fields_affected"])
CODES = list(TAXONOMY.anomaly_code)
NAME_OF = dict(zip(TAXONOMY.anomaly_code, TAXONOMY.anomaly_type))
FAMILY_OF = dict(zip(TAXONOMY.anomaly_code, TAXONOMY.family))
ACTOR_TYPE_OF = {"A1":"user","A2":"user","A3":"agent","A4":"agent","A5":"agent","A6":"agent","A7":"agent","A8":"approver","A9":"approver",
                 "B1":"user","B2":"user","B3":"agent","B4":"agent"}
MULTI_SESSION = {"A9", "B2"}            # instances spanning several sessions

def token_catalog():
    """Closed, schema-defined event-token vocabulary (does not depend on which tokens occur in training data)."""
    toks = ["session_start", "task_submit", "agent_start", "session_end", "approval_decision:approved", "approval_decision:rejected"]
    toks += [f"tool_call:{t}" for t in TOOLS] + [f"tool_call_denied:{t}" for t in TOOLS] + [f"approval_request:{t}" for t in APPROVAL_TOOLS]
    return toks
