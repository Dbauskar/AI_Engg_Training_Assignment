"""Rules-only triage when a required tool or every model is unavailable. Uses ONLY the alert payload.
Safe-fail contract: may recommend decline or escalate, NEVER approve."""

def rules_triage(alert, reason, version):
    ds = alert["detector_score"]; rec = "decline" if ds >= 0.85 else "escalate"
    return {"alert_id": alert["alert_id"], "version": version, "recommendation": rec, "confidence": 0.5, "degraded": True,
            "degraded_reason": reason, "status": "PENDING_HUMAN_REVIEW", "rules_fired": ["FALLBACK"],
            "evidence": [{"id": "E1", "tool": "alert", "field": "detector_score", "value": ds}],
            "claims": [{"text": f"Degraded mode ({reason}): upstream detector score {ds}; full investigation unavailable.", "evidence": ["E1"], "source": "tool"}],
            "rationale": f"DEGRADED MODE ({reason}). Rules-only triage from detector score {ds}. Human must investigate manually."}
