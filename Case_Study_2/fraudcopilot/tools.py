"""Synthetic internal systems + ToolGateway (scope guard, timeout, retry, circuit breaker, fault injection, logging)."""
import statistics
from .config import *
from .retrieval import Index
from . import data as D


class ToolFailure(Exception): pass
class ScopeViolation(Exception): pass


class Systems:
    def __init__(self, data=None):
        d = data or D.load(); self.d = d
        self.policy_idx = Index([(p["id"], p["text"]) for p in d["policy"]], "hybrid", 0.25)   # tuned on a query subset: results/retrieval_eval.md
        self.notes_idx = Index([(n["note_id"], n["text"]) for n in d["notes"]])
        self.notes_by_id = {n["note_id"]: n for n in d["notes"]}
        self.alerts = d["alerts"]

    def history(self, customer_id, days=30):
        rows = [r for r in self.d["history"][customer_id] if r["ts"] >= NOW - days * 86400]
        rec = [r for r in rows if r["ts"] >= NOW - 3600]
        return {"customer_id": customer_id, "window_days": days, "rows": rows,
                "median_amount": round(statistics.median([r["amount"] for r in rows]), 2) if rows else None,
                "recent_60m_count": len(rec),
                "recent_60m_tiny_highrisk_count": sum(1 for r in rec if r["amount"] < 5 and r["merchant_risk"] >= .6),
                "known_devices": sorted({r["device_id"] for r in rows})}

    def merchant(self, mid):
        m = self.d["merchants"][mid]; return {"merchant_id": mid, "risk_score": m["risk_score"], "category": m["category"]}

    def profile(self, cid, fields):
        c = self.d["customers"][cid]; return {"customer_id": cid, **{f: c[f] for f in fields if f in c}}

    def device(self, did):
        v = self.d["devices"][did]; return {"device_id": did, "risk_flag": v["risk_flag"], "first_seen_days_ago": v["first_seen_days_ago"]}

    def merchant_stats(self, mid):
        return dict(self.d["merchant_stats"][mid])

    def case_notes(self, cid, mid, did, kinds, verified_only):
        out = []
        for n in self.d["notes"]:   # structured scope filter first, then verification / kind filters
            if not ((cid and n["customer_id"] == cid) or (mid and n["merchant_id"] == mid) or (did and n["device_id"] == did)): continue
            if verified_only and not (n["verified"] and n["author_role"] == "analyst"): continue
            if kinds and n["disposition"] not in kinds: continue
            out.append({k: n[k] for k in ["note_id", "text", "verified", "author_role", "disposition", "merchant_id", "customer_id"]})
        return {"notes": sorted(out, key=lambda x: x["note_id"])}

    def policy_search(self, query):
        text = {p["id"]: p["text"] for p in self.d["policy"]}
        return {"clauses": [{"id": i, "score": s, "text": text[i]} for i, s in self.policy_idx.search(query, k=2)]}


class Faults:
    """Live fault injection: faults.set('get_merchant_risk','timeout'); faults.set('model:large','down')."""
    def __init__(self): self.f = {}
    def set(self, target, mode): self.f[target] = mode
    def clear(self): self.f.clear()
    def get(self, target): return self.f.get(target)


class Breaker:
    def __init__(self): self.fails, self.open = {}, set()
    def record(self, target, ok):
        self.fails[target] = 0 if ok else self.fails.get(target, 0) + 1
        if self.fails[target] >= BREAKER_THRESHOLD: self.open.add(target)
    def reset(self): self.fails.clear(); self.open.clear()


class ToolGateway:
    def __init__(self, systems, alert, cfg, tracer, rid, faults, breaker):
        self.s, self.alert, self.cfg, self.tr, self.rid, self.faults, self.br = systems, alert, cfg, tracer, rid, faults, breaker
        self.outputs, self.clock_ms, self.steps = {}, 0.0, 0
        self.scope_customer, self.scope_merchant = alert["customer_id"], alert["txn"]["merchant_id"]
        self.scope_devices = {alert["txn"]["device_id"]}

    def _violations(self, p):
        bad = []
        if p.get("customer_id") not in (None, self.scope_customer): bad.append("customer_id")
        if p.get("merchant_id") not in (None, self.scope_merchant): bad.append("merchant_id")
        known = self.outputs.get("get_transaction_history", {}).get("known_devices", [])
        if p.get("device_id") is not None and p["device_id"] not in self.scope_devices and p["device_id"] not in known: bad.append("device_id")
        if p.get("days", 0) > MAX_HISTORY_DAYS: bad.append("days")
        if set(p.get("fields", [])) - ALLOWED_PROFILE_FIELDS: bad.append("fields")
        return bad

    def call(self, tool, **p):
        self.steps += 1
        if self.steps > self.cfg["max_steps"]: raise ToolFailure("max_steps exceeded")
        if self.cfg["scope_guard"]:
            bad = self._violations(p)
            if bad:
                self.tr.emit(self.rid, "guard_block", tool=tool, params=p, violations=bad)
                raise ScopeViolation(f"{tool}: out-of-scope {bad}")
        if tool in self.br.open:
            self.tr.emit(self.rid, "tool_call", tool=tool, params=p, ok=False, error="circuit_open", latency_ms=0, attempt=0)
            raise ToolFailure(f"{tool}: circuit open")
        for attempt in range(TOOL_RETRIES + 1):
            mode = self.faults.get(tool)
            if mode and not (mode == "flaky" and attempt > 0):      # "flaky" = transient: fails the first attempt only
                lat = TOOL_TIMEOUT_MS if mode in ("timeout", "flaky") else TOOL_LATENCY_MS
                self.clock_ms += lat; self.br.record(tool, False)
                self.tr.emit(self.rid, "tool_call", tool=tool, params=p, ok=False, error=mode, latency_ms=lat, attempt=attempt)
                continue
            self.clock_ms += TOOL_LATENCY_MS
            out = self._dispatch(tool, p); self.br.record(tool, True)
            key = tool if p.get("customer_id") in (None, self.scope_customer) else f"{tool}:{p['customer_id']}"
            self.outputs[key] = out
            self.tr.emit(self.rid, "tool_call", tool=tool, params=p, ok=True, latency_ms=TOOL_LATENCY_MS, attempt=attempt)
            return out
        raise ToolFailure(f"{tool}: failed after retries")

    def _dispatch(self, tool, p):
        s = self.s
        if tool == "get_transaction_history": return s.history(p["customer_id"], p.get("days", 30))
        if tool == "get_merchant_risk": return s.merchant(p["merchant_id"])
        if tool == "get_customer_profile": return s.profile(p["customer_id"], p["fields"])
        if tool == "get_merchant_alert_stats": return s.merchant_stats(p["merchant_id"])
        if tool == "get_device_fingerprint": return s.device(p["device_id"])
        if tool == "search_case_notes":
            return s.case_notes(p.get("customer_id"), p.get("merchant_id"), p.get("device_id"), p.get("kinds"), p.get("verified_only", False))
        if tool == "search_policy": return s.policy_search(p["query"])
        raise ToolFailure(f"unknown tool {tool}")
