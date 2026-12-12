"""Hyperparameter sweep (retrieval-only, no LLM calls): top-k x RRF k x similarity gate x chunk sizes.
Objective = false-IDK rate (answerable items gated) + leak rate (should-abstain items that pass the gate and so reach the model; the
hallucination-exposure proxy), subject to doc recall@k >= target. If no config reaches the target, the objective is minimised among
configs within 0.02 of the best recall. Outputs eval/results/sweep.csv, sweep.png and sweep_best.yaml.
  python eval/sweep.py [--write]    # --write copies the winning values into configs/v2.yaml"""
import argparse, itertools, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pandas as pd, yaml
from eval.metrics import retrieval_scores
from src.config import load_pipeline
from src.ingest.indexer import build_index
from src.retrieve.hybrid import hybrid_search

TOPK, RRFK = [3, 5, 8], [30, 60]
THRESH = [round(0.40 + 0.05 * i, 2) for i in range(6)]            # 0.40 .. 0.65
CHUNKS = [(300, 250), (450, 250), (300, 350), (450, 350)]          # (manual size, wiki size)
items = [json.loads(l) for l in (ROOT / "eval/golden_set.jsonl").read_text().splitlines() if l.strip()]
target = yaml.safe_load((ROOT / "configs/kpi_targets.yaml").read_text())["retrieval"]["recall_at_5"]["target"]
bm_exact = load_pipeline("v2").retrieval.get("min_bm25_exact", 8.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); a = ap.parse_args()
    base = load_pipeline("v2"); rows = []
    for m, w in CHUNKS:
        name = f"_sweep_m{m}_w{w}"
        cfg = base.model_copy(deep=True); cfg.version = name; cfg.chunking["manual"]["size"] = m; cfg.chunking["wiki"]["size"] = w
        build_index(cfg, ROOT / "data/raw", ROOT / "indexes" / name)
        for rrf_k in RRFK:
            cfg.retrieval.update(final_k=max(TOPK), rrf_k=rrf_k, min_similarity=0.0)
            res = [(it, hybrid_search(it["query"], cfg, it["role"], name)) for it in items]
            for k in TOPK:
                sc = [(it, retrieval_scores([h for h in r.hits[:k]], it["expected_doc_ids"], k)) for it, r in res if not it["should_abstain"]]
                recall = sum(s["recall"] for _, s in sc) / len(sc); prec = sum(s["precision"] for _, s in sc) / len(sc); mrr = sum(s["mrr"] for _, s in sc) / len(sc)
                for thr in THRESH:
                    def gated(r):
                        hits = r.hits[:k]; top = max((h["score"] for h in hits), default=0)
                        return not hits or (top < thr and not any(h.get("bm25", 0) >= bm_exact for h in hits))
                    ans = [r for it, r in res if not it["should_abstain"]]; una = [r for it, r in res if it["should_abstain"]]
                    fidk = sum(gated(r) for r in ans) / len(ans); leak = sum(not gated(r) for r in una) / len(una)
                    rows.append(dict(manual=m, wiki=w, rrf_k=rrf_k, top_k=k, min_similarity=thr, recall=recall, precision=prec, mrr=mrr,
                                     false_idk=fidk, leak=leak, objective=fidk + leak))
        print(f"  swept chunk sizes manual={m} wiki={w}", flush=True)
    df = pd.DataFrame(rows); out = ROOT / "eval/results"; df.to_csv(out / "sweep.csv", index=False)
    feas = df[df.recall >= target]
    if feas.empty:
        pool = df[df.recall >= df.recall.max() - 0.02]; note = f"no config reaches recall {target}; best recall {df.recall.max():.3f}, minimising objective among configs within 0.02 of it"
    else:
        pool, note = feas, f"minimising objective subject to recall >= {target}"
    best = pool.sort_values(["objective", "top_k", "rrf_k"], ascending=[True, True, False]).iloc[0]
    print(note); print(best.to_string())
    yaml.safe_dump(dict(note=note, best={k: (float(v) if isinstance(v, float) else int(v)) for k, v in best.items()}), open(out / "sweep_best.yaml", "w"))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    sub = df[(df.manual == best.manual) & (df.wiki == best.wiki) & (df.rrf_k == best.rrf_k)]
    for k, g in sub.groupby("top_k"): ax[0].plot(g.min_similarity, g.objective, marker="o", label=f"top-k {k}")
    ax[0].set(title="Objective vs similarity gate (best chunk size, rrf k)", xlabel="min_similarity", ylabel="false-IDK + leak"); ax[0].legend()
    top = df[(df.min_similarity == best.min_similarity) & (df.rrf_k == best.rrf_k)]
    for (m, w), g in top.groupby(["manual", "wiki"]): ax[1].plot(g.top_k, g.recall, marker="o", label=f"manual {m} / wiki {w}")
    ax[1].axhline(target, ls="--", c="grey"); ax[1].set(title="Recall@k vs top-k by chunk size", xlabel="top-k", ylabel="recall"); ax[1].legend(fontsize=7)
    for k, g in sub.groupby("top_k"): ax[2].plot(g.false_idk, g.leak, marker="o", label=f"top-k {k}")
    ax[2].set(title="Gate trade-off (each point = a threshold)", xlabel="false IDK (answerable gated)", ylabel="leak (unanswerable reaching model)"); ax[2].legend()
    plt.tight_layout(); plt.savefig(out / "sweep.png", dpi=130)
    if a.write:
        p = ROOT / "configs/v2.yaml"; s = p.read_text()
        s = re.sub(r"manual: \{size: \d+", f"manual: {{size: {int(best.manual)}", s); s = re.sub(r"wiki: \{size: \d+", f"wiki: {{size: {int(best.wiki)}", s)
        for key, val in (("rrf_k", int(best.rrf_k)), ("final_k", int(best.top_k)), ("min_similarity", float(best.min_similarity))):
            s = re.sub(rf"(  {key}: )[\d.]+", rf"\g<1>{val}", s)
        p.write_text(s); print("wrote configs/v2.yaml (rebuild the v2 index: python scripts/build_index.py --version v2)")


if __name__ == "__main__":
    main()
