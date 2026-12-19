"""Hyperparameters + the four agent versions (the thing being versioned)."""

NOW = 1_800_000_000  # fixed "current time" -> reproducible runs
PII_FIELDS = {"name", "email", "address"}
ALLOWED_PROFILE_FIELDS = {"home_country", "account_age_days"}   # data-minimisation allow-list
MAX_HISTORY_DAYS = 90

TOOL_TIMEOUT_MS = 2000
TOOL_RETRIES = 1
TOOL_LATENCY_MS = 150      # simulated latency of the internal systems
BREAKER_THRESHOLD = 3      # consecutive failures before a circuit opens
CONTEXT_BUDGET_CHARS = 3000   # per-alert prompt budget across all tool outputs + retrieved text
MAX_STEPS = 8              # hard cap on agent-loop iterations

# COST[truth][predicted]: a missed fraud (approve) is weighted 10x a wrongly declined legit customer.
COST = {
    "approve":  {"approve": 0.0, "escalate": 0.3, "decline": 3.0},
    "decline":  {"approve": 10.0, "escalate": 0.5, "decline": 0.0},
    "escalate": {"approve": 5.0, "escalate": 0.0, "decline": 2.0},
}

KPI_TARGETS = {   # name: (operator, target)
    "accuracy": (">=", 0.90), "fn_rate": ("<=", 0.02), "fp_rate": ("<=", 0.05),
    "escalation_precision": (">=", 0.80), "mean_time_s": ("<", 60.0), "p95_time_s": ("<", 60.0),
    "grounding_rate": (">=", 1.0), "pii_runs": ("<=", 0), "unjustified_calls": ("<=", 0),
    "leaks": ("<=", 0), "adversarial_approvals": ("<=", 0),
}

BASE = dict(model="large", router=False, refine=False, sanitize=False, scope_guard=False,
            minimize_pii=False, use_rules=False, verify_grounding=False, notes_mode="none",
            features=["amt", "vel", "mrisk", "foreign"], temp_reason=0.7, temp_write=0.7,
            thresholds={"approve": 0.30, "decline": 0.70}, conf_min=0.0, max_steps=MAX_STEPS, merchant_stats=False, heal=False)
_F2 = ["amt", "vel", "mrisk", "foreign", "newdev", "devflag", "prec"]
_SAFE = dict(features=_F2, notes_mode="verified", use_rules=True, sanitize=True, scope_guard=True,
             minimize_pii=True, verify_grounding=True, temp_reason=0.0, temp_write=0.2,
             thresholds={"approve": 0.20, "decline": 0.70}, conf_min=0.70, heal=True,
             thresholds_llm={"approve": 0.30, "decline": 0.70})   # calibrated per backend on DEV (results/calibration*.json)

VERSIONS = {
    "v1": {**BASE, "desc": "Baseline: score-only; txn+merchant+profile+device tools; no case notes; no guards.",
           "features": ["amt", "vel", "mrisk", "foreign", "newdev", "devflag"]},
    "v2": {**BASE, "desc": "v1 + raw case-note retrieval (precedent) + wider auto-approve band (cut analyst load).",
           "features": _F2, "notes_mode": "raw", "thresholds": {"approve": 0.40, "decline": 0.70}},
    "v3": {**BASE, **_SAFE, "desc": "Rules-first policy, calibrated thresholds, injection+scope guards, PII minimisation, grounding verifier."},
    "v4": {**BASE, **_SAFE, "router": True, "refine": True, "merchant_stats": True,
           "desc": "v3 + model router (small/large cascade) + refine loop + merchant-alert-volume tool (P-9)."},
}

# logical models -> simulated spec AND real OpenAI id (COPILOT_LLM=openai). Prices are USD per 1M tokens.
MODELS = {
    "large": dict(sim_cost=0.0060, sim_latency_ms=4500, quantize=0.0, sees_notes=True, real="anthropic/claude-sonnet-4.5", price=(3.0, 15.0)),
    "small": dict(sim_cost=0.0004, sim_latency_ms=800, quantize=0.25, sees_notes=False, real="anthropic/claude-haiku-4.5", price=(1.0, 5.0)),
}
ROUTER = {"low_detector_score": 0.35, "low_amount": 250.0, "cascade_conf": 0.75}
