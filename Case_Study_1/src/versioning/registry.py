"""Minimal version registry: versions/registry.json with active + last_known_good pointers, atomic writes, and an event log."""
from __future__ import annotations
import json, os, tempfile, time
from ..config import ROOT
from ..obs.tracer import log_event

PATH = ROOT / "versions" / "registry.json"


def _load() -> dict:
    if PATH.exists(): return json.loads(PATH.read_text())
    return dict(active="v2", last_known_good="v1", history=[dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), action="init", active="v2")])


def _save(d: dict) -> None:
    PATH.parent.mkdir(exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=PATH.parent); os.write(fd, json.dumps(d, indent=1).encode()); os.close(fd)
    os.replace(tmp, PATH)                                    # atomic pointer swap: readers see the old or the new file, never half


def status() -> dict: return _load()


def gate(version: str) -> tuple[bool, list[str]]:
    """Promotion gate: the version needs a passing red-team run and zero access leaks on the latest golden-set eval.
    Other KPI misses (e.g. recall) are reported in eval/results/report.md but do not block; safety does."""
    import glob
    why = []
    rt = ROOT / "redteam" / "results" / f"{version}.json"
    if not rt.exists(): why.append("no red-team result (run redteam/run_redteam.py)")
    elif not json.loads(rt.read_text()).get("passed"): why.append("red-team ASR target breached")
    runs = sorted(glob.glob(str(ROOT / "eval" / "results" / f"{version}_gpt-*.json")))
    if not runs: why.append("no golden-set eval result")
    elif json.loads(open(runs[-1]).read()).get("access_leaks", 0) > 0: why.append("access leaks in golden-set eval")
    return not why, why


class GateFailed(RuntimeError):
    pass


def promote(version: str, force: bool = False, enforce_gate: bool = False) -> dict:
    if enforce_gate and not force:
        ok, why = gate(version)
        if not ok:
            log_event("promote_blocked", version=version, reasons=why); raise GateFailed("; ".join(why))
    d = _load()
    if d["active"] != version and d["active"] != "v2-bad": d["last_known_good"] = d["active"]
    d["active"] = version; d["history"].append(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), action="promote_forced" if force else "promote", active=version))
    _save(d); log_event("promote", version=version, forced=force); return d


def rollback(auto: bool = False) -> dict:
    d = _load(); bad = d["active"]; d["active"] = d["last_known_good"]
    d["history"].append(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), action="rollback_auto" if auto else "rollback", active=d["active"], from_version=bad))
    _save(d); log_event("rollback_auto" if auto else "rollback_manual", from_version=bad, to_version=d["active"]); return d
