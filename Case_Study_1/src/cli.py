"""Command line: ask | status | history | rollback | promote <version> [--force]."""
import argparse, json
from .pipeline import run


def main():
    ap = argparse.ArgumentParser(prog="python -m src.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("query"); a.add_argument("--version", default="v1")
    a.add_argument("--role", default="L1", choices=["L1", "L2"]); a.add_argument("--model"); a.add_argument("--json", action="store_true")
    sub.add_parser("status"); sub.add_parser("history"); sub.add_parser("rollback")
    pr = sub.add_parser("promote"); pr.add_argument("version"); pr.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd in ("status", "history", "rollback", "promote"):
        from .versioning import registry
        if args.cmd == "rollback": registry.rollback()
        if args.cmd == "promote":
            try: registry.promote(args.version, args.force, enforce_gate=True)
            except registry.GateFailed as e: print("PROMOTION BLOCKED:", e); raise SystemExit(1)
        d = registry.status()
        if args.cmd == "history": print(json.dumps(d["history"], indent=1))
        else: print(f"active={d['active']} last_known_good={d['last_known_good']}")
        return
    r = run(args.query, args.role, args.version, args.model)
    if args.json:
        print(json.dumps(dict(version=r.version, role=r.role, verdict=r.verdict, text=r.text, retrieved=r.retrieved,
                              confidence=r.confidence, conflict=r.conflict, latency_s=round(r.latency_s, 2), cost_usd=r.cost_usd, model=r.model, notes=r.notes), indent=1))
        return
    print(f"[{r.version} | {r.role} | {r.verdict} | conf={r.confidence}({r.confidence_score}) | conflict={r.conflict.get('conflict', False)} | {r.model or 'no model'} | {r.latency_s:.1f}s | ${r.cost_usd:.5f} | {r.notes}]")
    print(r.text)
    print("sources:", ", ".join(f"{h['doc_id']}({h['score']})" for h in r.retrieved))


if __name__ == "__main__":
    main()
