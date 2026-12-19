"""Version registry with KPI-gated deploy, auto-rollback and manual rollback. State is a JSON file."""
import json, os
from .config import VERSIONS

PATH = os.path.join(os.path.dirname(__file__), "..", "state", "registry.json")


def _load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {"active": "v1", "history": ["v1"]}


def _save(s):
    os.makedirs(os.path.dirname(PATH), exist_ok=True); json.dump(s, open(PATH, "w"), indent=1)


def active(): return _load()["active"]
def history(): return _load()["history"]


def reset(v="v1"): _save({"active": v, "history": [v]})


def deploy(v, gate_ok=True):
    s = _load()
    if v not in VERSIONS: raise KeyError(v)
    if not gate_ok:
        return {"deployed": False, "active": s["active"], "msg": f"gate FAILED for {v}; staying on {s['active']} (auto-rollback)"}
    s["history"].append(v); s["active"] = v; _save(s)
    return {"deployed": True, "active": v, "msg": f"deployed {v}"}


def rollback():
    s = _load()
    if len(s["history"]) < 2: return {"active": s["active"], "msg": "nothing to roll back to"}
    cur = s["history"].pop(); s["active"] = s["history"][-1]; _save(s)
    return {"active": s["active"], "msg": f"rolled back {cur} -> {s['active']}"}
