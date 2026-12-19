"""Human-in-the-loop checkpoint. The agent only emits PENDING_HUMAN_REVIEW briefs; only sign_off() (called by an
analyst UI, never by the agent) finalises, and it refuses anonymous sign-off."""
import json, os, time

LOG = os.path.join(os.path.dirname(__file__), "..", "state", "signoffs.jsonl")


class SignOffError(Exception): pass


def sign_off(brief, analyst_id, decision, reason=""):
    if not analyst_id or not str(analyst_id).strip(): raise SignOffError("analyst_id required: the copilot cannot finalise on its own")
    if decision not in ("approve", "decline", "escalate"): raise SignOffError("invalid decision")
    if brief.get("status") != "PENDING_HUMAN_REVIEW": raise SignOffError("brief not pending review")
    rec = {"alert_id": brief["alert_id"], "analyst_id": analyst_id, "copilot_rec": brief["recommendation"], "final": decision,
           "overrode_copilot": decision != brief["recommendation"], "reason": reason, "t": time.time()}
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f: f.write(json.dumps(rec) + "\n")
    return {**brief, "status": "FINAL", "final_decision": decision, "signed_by": analyst_id}
