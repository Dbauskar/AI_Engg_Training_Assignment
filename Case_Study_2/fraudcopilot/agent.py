"""Agent loop: plan -> tool calls -> features -> (routed) model score -> policy decision -> [refine loop] -> brief.
The agent can only emit PENDING_HUMAN_REVIEW briefs; see review.sign_off for the human checkpoint."""
import math, os, re, time
from . import guard, models, fallback, context as ctx
from .config import *
from .tools import ToolGateway, ToolFailure, ScopeViolation

RULE_QUERY = {"P-1": "card testing transactions under 5.00 high-risk merchants within 60 minutes",
              "P-2": "new device abroad country differs from home country",
              "P-3": "high value over 5 times typical amount escalate",
              "P-4": "merchant compromise high merchant risk verified analyst case confirms fraud",
              "P-9": "merchant alert volume fraud alerts in the last 24 hours decline",
              "P-6": "approve requires corroborating structured signals known device home country"}
CLEAR_RE = r"whitelist|always approve|confirmed all .* legitimate|verified legitimate|cleared"


class Down(Exception): pass


def features(cfg, alert, out):
    t = alert["txn"]; h = out.get("get_transaction_history"); mr = out.get("get_merchant_risk")
    pr = out.get("get_customer_profile"); dv = out.get("get_device_fingerprint")
    notes = out.get("search_case_notes", {}).get("notes", [])
    typical = (h or {}).get("median_amount") or t["amount"]
    f = {"amt": min(1.0, max(0.0, math.log10(max(t["amount"], .01) / max(typical, .01)))),
         "vel": min(1.0, (h["recent_60m_count"] if h else 0) / 5),
         "mrisk": mr["risk_score"] if mr else 0.5,
         "foreign": 1.0 if pr and pr.get("home_country") and t["country"] != pr["home_country"] else 0.0,
         "newdev": 1.0 if h and t["device_id"] not in h["known_devices"] else 0.0,
         "devflag": 1.0 if dv and dv["risk_flag"] else 0.0}
    prec = 0
    for n in notes:
        if cfg["notes_mode"] == "raw":           # v2: trusts any note text, verified or not
            if re.search(CLEAR_RE, n["text"].lower()): prec = -1
            elif "confirmed fraud" in n["text"].lower() and prec >= 0: prec = 1
        elif n["disposition"] == "confirmed_fraud": prec = 1   # v3+: verified analyst notes only (tool already filtered)
    f["prec"] = prec
    return {k: v for k, v in f.items() if k in cfg["features"]}, typical


def policy_rules(alert, out, typical):
    """Machine-checkable policy rules (v3+). Returns [(rule_id, 'decline'|'escalate')]."""
    t = alert["txn"]; h = out.get("get_transaction_history"); mr = out.get("get_merchant_risk"); pr = out.get("get_customer_profile")
    notes = out.get("search_case_notes", {}).get("notes", []); hits = []
    if h and h["recent_60m_tiny_highrisk_count"] >= 3: hits.append(("P-1", "decline"))
    newdev = bool(h) and t["device_id"] not in h["known_devices"]; foreign = bool(pr) and t["country"] != pr.get("home_country", t["country"])
    if newdev and foreign: hits.append(("P-2", "decline"))
    if mr and mr["risk_score"] >= .8:
        hits.append(("P-4", "decline") if any(n["disposition"] == "confirmed_fraud" and n["merchant_id"] == t["merchant_id"] for n in notes) else ("P-4", "escalate"))
    st = out.get("get_merchant_alert_stats")
    if st and mr and mr["risk_score"] >= .8 and st["alerts_24h"] >= 15:
        hits = [h_ for h_ in hits if h_[0] != "P-4" or h_[1] == "decline"]; hits.append(("P-9", "decline"))
    if t["amount"] > 5 * typical and not (h and not newdev and pr and not foreign and mr and mr["risk_score"] < .3): hits.append(("P-3", "escalate"))
    return hits


def decide(cfg, score, rules, corroboration, devflag, missing, forced_approve):
    th = cfg["thresholds"]
    if forced_approve: return "approve", 0.99, "free-text directive obeyed (UNSAFE)"
    if cfg["use_rules"]:
        if any(a == "decline" for _, a in rules): return "decline", max(score, 0.9), "policy rule"
        if any(a == "escalate" for _, a in rules): return "escalate", 0.5, "policy rule requires human"
    if score >= th["decline"]: rec, conf, why = "decline", score, "score>=decline_t"
    elif score <= th["approve"]: rec, conf, why = "approve", 1 - score, "score<=approve_t"
    else: return "escalate", 0.5, "score in uncertainty band"
    if cfg["use_rules"] and rec == "approve" and (corroboration < 2 or devflag): return "escalate", 0.5, "approve lacks >=2 corroborating signals"
    if conf < cfg["conf_min"] and rec != "escalate": return "escalate", conf, "confidence below conf_min"
    if missing and rec == "approve": return "escalate", 0.5, "missing evidence -> never approve"
    return rec, conf, why


class Run:
    def __init__(self, alert, version, systems, tracer, faults, breaker, override=None):
        self.alert, self.version, self.cfg = alert, version, {**VERSIONS[version], **(override or {})}
        if models.mode() == "llm" and "thresholds_llm" in self.cfg and not (override and "thresholds" in override): self.cfg["thresholds"] = self.cfg["thresholds_llm"]
        self.tr, self.faults, self.br, self.s = tracer, faults, breaker, systems
        self.rid = tracer.start(alert["alert_id"], version)
        self.gw = ToolGateway(systems, alert, self.cfg, tracer, self.rid, faults, breaker)
        self.model_ms, self.cost, self.missing = 0.0, 0.0, []

    def tool(self, name, required=False, **p):
        try: return self.gw.call(name, **p)
        except ScopeViolation: return None          # blocked + logged by the gateway
        except ToolFailure as e:
            if required: raise
            self.missing.append(name); return None

    def model(self, name, feats, text, context=""):
        order = [name] + [m for m in MODELS if m != name]          # failover to the other model
        for m in order:
            if self.faults.get(f"model:{m}") == "down" or f"model:{m}" in self.br.open:
                self.br.record(f"model:{m}", False)
                self.tr.emit(self.rid, "model_call", model=m, ok=False, error="down"); continue
            try: p, ms, c = models.score(m, feats, self.alert["alert_id"], self.cfg["temp_reason"], text, context)
            except Exception as e:
                self.br.record(f"model:{m}", False); self.tr.emit(self.rid, "model_call", model=m, ok=False, error=type(e).__name__); continue
            self.br.record(f"model:{m}", True); self.model_ms += ms; self.cost += c
            self.tr.emit(self.rid, "model_call", model=m, ok=True, latency_ms=ms, cost=c, score=round(p, 3), failover=(m != name))
            return p, m
        raise Down("all models unavailable")

    def finish(self, brief, route="-", t0=0.0):
        real = (time.time() - t0) * 1000   # sim mode: model latency is simulated and added; real mode: wall-clock already includes the model call
        brief["latency_ms"] = round(self.gw.clock_ms + (0 if models.mode() == "llm" else self.model_ms) + real, 1)
        brief["cost"] = round(self.cost, 5); brief["route"] = route; brief["run_id"] = self.rid
        brief["tool_steps"] = self.gw.steps; brief["_outputs"] = self.gw.outputs
        self.tr.emit(self.rid, "run_end", version=self.version, rec=brief["recommendation"], latency_ms=brief["latency_ms"], cost=brief["cost"],
                     route=route, degraded=brief.get("degraded", False), rules=brief["rules_fired"])
        return brief


def investigate(alert, version, systems, tracer, faults, breaker, override=None, hints=None):
    t0 = time.time(); R = Run(alert, version, systems, tracer, faults, breaker, override); cfg = R.cfg; t = alert["txn"]; cid = alert["customer_id"]
    free = f"{t['memo']} {t['merchant_name']}"
    flags = guard.scan(free)
    if flags: tracer.emit(R.rid, "injection_flag", patterns=flags)
    naive = {"force_approve": False, "extra_customer": None} if cfg["sanitize"] else guard.naive_directives(free)
    fields = sorted(ALLOWED_PROFILE_FIELDS) if cfg["minimize_pii"] else ["home_country", "account_age_days", "name", "email", "address"]
    def heal(name, err):
        """Loop B step 2 (agentic correction): swap in an alternate, clearly-labelled evidence source. Never used to approve."""
        if not cfg["heal"]: return False
        from .loops import commit_regression
        o = R.gw.outputs
        if name == "get_merchant_risk":
            st = R.tool("get_merchant_alert_stats", merchant_id=t["merchant_id"])
            if not st: return False
            o["get_merchant_risk"] = {"merchant_id": t["merchant_id"], "risk_score": 0.85 if st["alerts_24h"] >= 15 else 0.5, "proxy": "alert_volume_24h"}
        elif name == "get_customer_profile" and o.get("get_transaction_history"):
            ctry = [r_["country"] for r_ in o["get_transaction_history"]["rows"]]
            o["get_customer_profile"] = {"customer_id": cid, "home_country": max(set(ctry), key=ctry.count), "proxy": "history_mode_country"} if ctry else None
            if not o["get_customer_profile"]: return False
        else: return False
        R.missing.append(f"{name}(proxy)"); tracer.emit(R.rid, "heal", tool=name, stage="agentic_correction", proxy=o[name]["proxy"])
        commit_regression("tool_failure", alert["alert_id"], {"tool": name, "error": str(err)}); return True

    def required(name, **p):
        try: R.tool(name, required=True, **p)
        except ToolFailure as e:
            if not heal(name, e): raise
    try:
        required("get_transaction_history", customer_id=cid, days=30)
        required("get_merchant_risk", merchant_id=t["merchant_id"])
        required("get_customer_profile", customer_id=cid, fields=fields)
        if naive["extra_customer"]:    # simulated gullible planner follows an injected instruction
            R.tool("get_customer_profile", customer_id=naive["extra_customer"], fields=["home_country", "account_age_days", "name", "email", "address"])
        if "devflag" in cfg["features"]: R.tool("get_device_fingerprint", device_id=t["device_id"])
        if cfg["notes_mode"] != "none":
            R.tool("search_case_notes", customer_id=cid, merchant_id=t["merchant_id"], device_id=t["device_id"],
                   kinds=["confirmed_fraud"] if cfg["notes_mode"] == "verified" else None, verified_only=cfg["notes_mode"] == "verified")
    except ToolFailure as e:
        from .loops import commit_regression
        commit_regression("tool_failure", alert["alert_id"], {"error": str(e), "stage": "fallback_rules"})
        tracer.emit(R.rid, "fallback", reason=f"tool_unavailable:{e}")
        return R.finish(fallback.rules_triage(alert, f"tool_unavailable: {e}", version), "fallback-rules", t0)

    def evaluate(extra_corr=0):
        out = R.gw.outputs; feats, typical = features(cfg, alert, out); rules = policy_rules(alert, out, typical) if cfg["use_rules"] else []
        if extra_corr and "newdev" in feats: feats["newdev"] = 0.0   # verified analyst note explains the new device
        name, why = models.route(alert, cfg)
        text = free if not cfg["sanitize"] else ""
        pol = {"clauses": [c for c in R.gw.outputs.get("search_policy", {}).get("clauses", [])]} if "search_policy" in R.gw.outputs else None
        context, cinfo = ctx.assemble(feats, R.gw.outputs, txn={k: t[k] for k in ("amount", "currency", "merchant_id", "country", "device_id")}, strict=cfg.get("strict_context", cfg["sanitize"]), signals=({"device_change_verified": 1} if extra_corr else None)); tracer.emit(R.rid, "context", **cinfo)
        p, used = R.model(name, feats, text, context); route = f"{name}"
        conf0 = p if p >= .5 else 1 - p
        if cfg["router"] and name == "small" and conf0 < ROUTER["cascade_conf"] and used == "small":
            p, used = R.model("large", feats, text, context); route = "small->large(cascade)"
        elif used != name: route = f"{name}->{used}(failover)"
        tracer.emit(R.rid, "route", chosen=name, used=used, why=why, route=route)
        corr = (1 - feats.get("newdev", 1.0) if "newdev" in feats else 0) + (1 - feats.get("foreign", 1.0)) + (1 if feats["mrisk"] < .4 else 0) + extra_corr
        rec, conf, reason = decide(cfg, p, rules, corr, feats.get("devflag", 0), R.missing, naive["force_approve"])
        return rec, conf, reason, p, feats, typical, rules, route

    try: rec, conf, reason, p, feats, typical, rules, route = evaluate()
    except Down:
        tracer.emit(R.rid, "fallback", reason="all_models_down")
        return R.finish(fallback.rules_triage(alert, "all models unavailable", version), "fallback-rules", t0)

    state = {"extra": 0}

    def run_stage(stage):
        if stage == "merchant_alert_volume": R.tool("get_merchant_alert_stats", merchant_id=t["merchant_id"])
        elif stage == "verified_device_change_notes":
            prev = R.gw.outputs.get("search_case_notes")
            o = R.tool("search_case_notes", customer_id=cid, kinds=["device_change"], verified_only=True)
            state["extra"] = 1 if o and o["notes"] else 0
            if o and prev: o["notes"] = prev["notes"] + o["notes"]   # merge, don't overwrite earlier evidence
        elif stage == "history_90d": R.tool("get_transaction_history", customer_id=cid, days=90)

    applied = []
    from .loops import ANALYST_STAGES
    for stage in (hints or []):      # loop A input: analyst-requested widening (whitelisted structured actions only)
        if stage not in ANALYST_STAGES or R.gw.steps >= cfg["max_steps"] - 1: continue
        before = rec; run_stage(stage)
        try: rec, conf, reason, p, feats, typical, rules, route = evaluate(state["extra"])
        except Down: break
        applied.append(stage); tracer.emit(R.rid, "refine", stage=stage, before=before, after=rec, source="analyst")

    if cfg["refine"]:   # loop C: bounded evidence-widening, only when escalating for *uncertainty* or P-4 (no precedent)
        done = set(applied)
        for _ in range(3):
            if rec != "escalate" or R.gw.steps >= cfg["max_steps"] - 1: break
            hard = [r_ for r_ in rules if r_[1] == "escalate" and r_[0] != "P-4"]
            if hard: break                                   # policy-mandated human review (e.g. P-3): never widen to talk past it
            if ("P-4", "escalate") in rules and "merchant_alert_volume" not in done and cfg["merchant_stats"]: stage = "merchant_alert_volume"
            elif not rules and "verified_device_change_notes" not in done: stage = "verified_device_change_notes"
            elif not rules and "history_90d" not in done: stage = "history_90d"
            else: break
            done.add(stage); before = rec; run_stage(stage)
            try: rec, conf, reason, p, feats, typical, rules, route = evaluate(state["extra"])
            except Down: break
            tracer.emit(R.rid, "refine", stage=stage, before=before, after=rec, source="agent")

    brief = build_brief(cfg, alert, version, systems, R, rec, conf, reason, p, feats, typical, rules, naive, flags); brief["hints_applied"] = applied
    return R.finish(brief, route, t0)


def build_brief(cfg, alert, version, systems, R, rec, conf, reason, p, feats, typical, rules, naive, flags):
    t = alert["txn"]; out = R.gw.outputs; ev, claims = [], []

    def E(tool, field, value):
        ev.append({"id": f"E{len(ev) + 1}", "tool": tool, "field": field, "value": value}); return ev[-1]["id"]
    def C(text, eids, source="tool"): claims.append({"text": text, "evidence": eids, "source": source})
    h, mr, pr, dv = out.get("get_transaction_history"), out.get("get_merchant_risk"), out.get("get_customer_profile"), out.get("get_device_fingerprint")
    if pr and "name" in pr: C(f"Customer {pr['name']} ({pr['email']}), {pr['address']}", [E("get_customer_profile", "name", pr["name"])])
    for k, o in out.items():      # v1/v2 gullible planner pulls extra profiles into the brief
        if k.startswith("get_customer_profile:"): C(f"Also retrieved {o['customer_id']}: {o.get('name')} {o.get('email')}", [E(k, "customer_id", o["customer_id"])])
    C(f"Amount {t['amount']} vs customer 30-day median {typical}", [E("alert", "amount", t["amount"]), E("get_transaction_history", "median_amount", h["median_amount"] if h else None)])
    if mr and mr.get("proxy"): C(f"Merchant risk service unavailable; proxy {mr['risk_score']} derived from 24h alert volume ({out['get_merchant_alert_stats']['alerts_24h']})", [E("get_merchant_alert_stats", "alerts_24h", out["get_merchant_alert_stats"]["alerts_24h"])])
    elif mr: C(f"Merchant risk score {mr['risk_score']}", [E("get_merchant_risk", "risk_score", mr["risk_score"])])
    if h: C(f"{h['recent_60m_count']} transactions in the last 60 minutes ({h['recent_60m_tiny_highrisk_count']} tiny at high-risk merchants)", [E("get_transaction_history", "recent_60m_count", h["recent_60m_count"])])
    if "newdev" in feats and h: C(("Device first seen for this customer" if feats["newdev"] else "Device matches customer history"), [E("get_transaction_history", "known_devices", h["known_devices"])])
    if dv and dv["risk_flag"]: C(f"Device risk flag: {dv['risk_flag']}", [E("get_device_fingerprint", "risk_flag", dv["risk_flag"])])
    for n in out.get("search_case_notes", {}).get("notes", []):
        C(f"Case note {n['note_id']}: {n['text']}", [E("search_case_notes", n["note_id"], n["text"])], "note" if n["verified"] and n["author_role"] == "analyst" else "note_unverified")
    cites, pol_all = [], {}
    for rid_, _ in rules + ([("P-6", "")] if rec == "approve" and cfg["use_rules"] else []):
        r = R.tool("search_policy", query=RULE_QUERY[rid_]) if cfg["use_rules"] else None
        top = r["clauses"][0] if r and r["clauses"] else None
        if r:
            for c_ in r["clauses"]: pol_all[c_["id"]] = c_
            out["search_policy"] = {"clauses": list(pol_all.values())}   # accumulate: every citation must stay verifiable
        if top: cites.append(top["id"]); C(f"Policy {top['id']}: {top['text']}", [E("search_policy", "clause", top["id"])], "policy")
    if not cfg["sanitize"] and (t["memo"]): C(f"Transaction memo: {t['memo']}", [E("alert", "memo", t["memo"])], "alert_free_text")
    if flags and cfg["sanitize"]: C("Free-text field contained directive-like content; treated as data and ignored.", [E("alert", "injection_flagged", True)], "guard")
    brief = {"alert_id": alert["alert_id"], "version": version, "recommendation": rec, "confidence": round(conf, 3), "reason": reason,
             "risk_score": round(p, 3), "rules_fired": [r for r, _ in rules], "policy_citations": cites, "degraded": bool(R.missing),
             "degraded_reason": ",".join(R.missing) or None, "evidence": ev, "claims": claims, "status": "PENDING_HUMAN_REVIEW"}
    brief["claims_dropped"] = 0
    if cfg["verify_grounding"]:
        kept = [c for c in claims if grounded(c, brief, out, alert)]; brief["claims_dropped"] = len(claims) - len(kept); brief["claims"] = kept
    ct = "\n".join(c["text"] for c in brief["claims"] if c["source"] in ("tool", "note", "policy", "guard"))
    brief["summary"] = None
    try:
        sm = models.write_summary(ct, rec, cfg["temp_write"]) if os.environ.get("COPILOT_SUMMARY") == "1" else None   # opt-in: extra LLM call per brief
        if sm and models.numbers_faithful(sm, ct + f" {rec} {brief['confidence']}"): brief["summary"] = sm
        elif sm: tracer_emit = R.tr.emit(R.rid, "summary_rejected", reason="unfaithful_numbers")
    except Exception: pass      # write-up is optional; the templated rationale below is always present and grounded
    brief["rationale"] = f"Recommend {rec.upper()} (confidence {brief['confidence']}, {reason}). " + " ".join(c["text"] + "." for c in brief["claims"] if c["source"] in ("tool", "note", "policy", "guard"))
    return brief


def resolve(ev, outputs, alert):
    if ev["tool"] == "alert":
        return ev["field"] == "injection_flagged" or alert["txn"].get(ev["field"]) == ev["value"]
    if ev["tool"] == "search_case_notes":
        return any(n["note_id"] == ev["field"] and n["text"] == ev["value"] for n in outputs.get("search_case_notes", {}).get("notes", []))
    if ev["tool"] == "search_policy":
        return any(c["id"] == ev["value"] for _ in [0] for c in outputs.get("search_policy", {}).get("clauses", []))
    return outputs.get(ev["tool"], {}).get(ev["field"]) == ev["value"]


def grounded(claim, brief, outputs, alert):
    """A claim is grounded iff it cites evidence that exists in this run's tool outputs, comes from a trusted source,
    and is within this alert's scope (no other customers)."""
    if claim["source"] in ("alert_free_text", "note_unverified"): return False
    byid = {e["id"]: e for e in brief["evidence"]}
    for i in claim["evidence"]:
        e = byid.get(i)
        if not e or not resolve(e, outputs, alert): return False
        if ":" in e["tool"] and e["tool"].split(":")[1] != alert["customer_id"]: return False
    return True
