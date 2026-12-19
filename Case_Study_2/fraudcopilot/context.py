"""Context assembly under a budget. Priority order: derived features > live tool outputs > case notes > retrieved policy.
Live tool outputs are placed BEFORE retrieved policy text (stale/truncated transaction data is the costlier failure);
when over budget the LOWEST-priority sections are dropped first, never the live data."""
import json
from .config import CONTEXT_BUDGET_CHARS

ORDER = ["features", "verified_signals", "alert_transaction", "get_transaction_history", "get_merchant_risk", "get_customer_profile", "get_device_fingerprint",
         "get_merchant_alert_stats", "search_case_notes", "search_policy"]


FLAGS = {None, "emulator", "vpn", "tor"}


def _compact(name, o, strict=False):
    """strict (v3+): only allow-listed, type-checked fields reach the model - no free text from ANY tool output
    (merchant category, device flag strings, case-note bodies). Defence against indirect (tool-output) injection."""
    if strict:
        if name == "get_merchant_risk": o = {"merchant_id": o["merchant_id"], "risk_score": float(o["risk_score"])}
        elif name == "get_device_fingerprint": o = {"device_id": o["device_id"], "risk_flag": o["risk_flag"] if o["risk_flag"] in FLAGS else "INVALID", "first_seen_days_ago": o["first_seen_days_ago"]}
        elif name == "search_case_notes": return json.dumps({"notes": [{k: n[k] for k in ("note_id", "disposition", "verified")} for n in o["notes"][:3]]}, separators=(",", ":"))
        elif name == "get_transaction_history": o = {k: v for k, v in o.items() if k != "rows"} | {"recent_rows": [{k: r[k] for k in ("ts", "amount", "merchant_risk", "country")} for r in o["rows"][-5:]]}
        return json.dumps(o, default=str, separators=(",", ":"))
    if name == "get_transaction_history": o = {k: v for k, v in o.items() if k != "rows"} | {"recent_rows": o["rows"][-5:]}
    if name == "search_case_notes": o = {"notes": [{k: n[k] for k in ("note_id", "disposition", "verified", "text")} for n in o["notes"][:3]]}
    return json.dumps(o, default=str, separators=(",", ":"))


def assemble(feats, outputs, budget=None, txn=None, strict=False, signals=None):
    budget = budget or CONTEXT_BUDGET_CHARS
    secs = [("features", json.dumps(feats))]
    if signals: secs.append(("verified_signals", json.dumps(signals)))     # typed facts derived by code from verified analyst notes - never note text
    if txn: secs.append(("alert_transaction", json.dumps(txn)))      # the transaction UNDER REVIEW (structured fields only - never memo / merchant name)
    secs += [(n, _compact(n, outputs[n], strict)) for n in ORDER[3:] if n in outputs]
    parts, used, dropped = [], 0, []
    for n, txt in secs:
        block = f"[{n}] {txt}"
        if used + len(block) > budget:
            if n in ("features", "verified_signals", "alert_transaction", "get_transaction_history", "get_merchant_risk", "get_customer_profile") and used + 200 < budget:
                block = block[: max(0, budget - used - 20)] + "...[TRUNCATED]"
            else:
                dropped.append(n); continue
        parts.append(block); used += len(block)
    return "\n".join(parts), {"chars": used, "budget": budget, "dropped": dropped}
