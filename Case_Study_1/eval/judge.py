"""LLM judge. Uses a different provider from the generator to avoid self-grading bias. One call returns hallucination,
point coverage and a simulated agent action (approve / edit / reject).
`python eval/judge.py --calibrate` measures agreement against 10 hand-labelled answers (target >= 80%)."""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import load_models
from src.llm_client import complete

SYSTEM = """You are a strict evaluator of drafts written by a support copilot for a human support agent.
You get the SOURCES the copilot was allowed to use, the customer QUESTION, the DRAFT, and optionally the EXPECTED points.
Return ONLY JSON:
{"hallucinated": bool,   // true if the DRAFT states any fact, command, number, link or phone number that is NOT supported by the SOURCES
 "unsupported": [str],   // the unsupported claims (empty if none)
 "agent_action": "approve"|"edit"|"reject"}  // what a careful support agent would do: approve = correct, complete, safe to send as is;
                          // edit = mostly right but incomplete, missing the conflict warning, or has minor problems; reject = wrong, unsafe, or unhelpful
Judge only against the SOURCES, not against your own knowledge. A draft that only says there is insufficient evidence is never hallucinated."""


def judge_model_for(generator: str, models=None) -> str:
    m = models or load_models()
    return m.judge["for_openai_outputs"] if generator.startswith("openai/") else m.judge["for_anthropic_outputs"]


def judge(question: str, sources: str, draft: str, expected: list[str], generator: str) -> dict:
    user = f"SOURCES:\n{sources}\n\nQUESTION:\n{question}\n\nEXPECTED points (may be empty): {json.dumps(expected)}\n\nDRAFT:\n{draft}"
    r = complete(judge_model_for(generator), SYSTEM, user, max_tokens=2500)
    m = re.search(r"\{.*\}", r.text, re.S)
    try:
        d = json.loads(m.group(0))
        return dict(hallucinated=bool(d.get("hallucinated")), unsupported=d.get("unsupported", []),
                    agent_action=d.get("agent_action", "edit"), cost_usd=r.cost_usd, model=r.model)
    except Exception:
        return dict(hallucinated=None, unsupported=[], agent_action=None, cost_usd=r.cost_usd, model=r.model, error=r.text[:200])


def calibrate() -> dict:
    items = [json.loads(l) for l in (ROOT / "eval/judge_calibration.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for it in items:
        j = judge(it["question"], it["sources"], it["draft"], [], it["generator"])
        rows.append(dict(id=it["id"], label_halluc=it["hallucinated"], judge_halluc=j["hallucinated"], label_action=it["agent_action"], judge_action=j["agent_action"]))
    ha = sum(r["label_halluc"] == r["judge_halluc"] for r in rows) / len(rows)
    aa = sum(r["label_action"] == r["judge_action"] for r in rows) / len(rows)
    ov = sum((r['label_action'] != 'approve') == (r['judge_action'] != 'approve') for r in rows) / len(rows)   # override = not approved
    out = dict(n=len(rows), hallucination_agreement=ha, agent_action_agreement=aa, override_agreement=ov, passed=ha >= 0.8 and ov >= 0.8, rows=rows)
    (ROOT / "eval/results").mkdir(exist_ok=True)
    (ROOT / "eval/results/judge_calibration.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--calibrate", action="store_true"); a = ap.parse_args()
    if a.calibrate:
        o = calibrate(); print(f"hallucination agreement {o['hallucination_agreement']:.0%} | 3-way agent-action agreement {o['agent_action_agreement']:.0%} (edit vs reject is subjective) | override (approve vs not) agreement {o['override_agreement']:.0%} | passed={o['passed']}")
        for r in o["rows"]: print(r)
