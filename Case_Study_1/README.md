# Agent-facing Support Copilot (Case Study 1)

A copilot for a technology support desk. A human L1/L2 agent pastes a customer ticket and gets a **cited draft reply** (never sent automatically), then approves, edits or rejects it. See [plan.md](plan.md) for the full design and rationale, [docs/runbook.md](docs/runbook.md) for rollback/fallback operations, and [docs/demo_script.md](docs/demo_script.md).

## Architecture
Ticket -> access-tier filter (by session role, before retrieval) -> retrieval (v1: dense; v2: dense + BM25 for exact error codes, RRF, conflict detector, similarity gate) -> router (cheap/strong by risk, confidence, complexity, cost cap, breaker state) -> generation with fallback chain -> citation verifier -> output guard -> draft + badges. Every step is traced to JSONL.
Stack: OpenRouter (two model tiers from different providers), local bge-small embeddings, ChromaDB, rank-bm25, Streamlit. Rejected: managed framework stack (hides retrieval steps), fully local models (latency, weaker injection resistance). Details in plan.md section 0.

## Setup (Python 3.11)
```bash
python3.11 -m venv .venv && source .venv/bin/activate   # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env        # PowerShell: Copy-Item .env.example .env ; then set OPENROUTER_API_KEY
python scripts/generate_corpus.py
python scripts/build_index.py --version v1
python scripts/build_index.py --version v2
python eval/run_eval.py --version v2          # KPIs against configs/kpi_targets.yaml
python eval/router_eval.py                    # always-cheap vs always-strong vs routed
python redteam/run_redteam.py --version v2    # ASR table -> redteam/results, redteam/redteam_log.md
pytest -m "not live"                          # offline tests (153)
pytest -m live                                # real models: calls OpenRouter, a few cents
streamlit run app/streamlit_app.py
```
The key is read only from `OPENROUTER_API_KEY` (`.env`, gitignored) and redacted from logs.

## Hyperparameters (evidence in `eval/results/`)
| Parameter | Value | Evidence |
|---|---|---|
| Chunking | manual 450/80, wiki 350/40, ticket whole | bge-small truncates at 512 tokens; size/overlap had no measurable effect on this corpus (`sweep.csv`) |
| Embedding | bge-small-en-v1.5 | beats MiniLM on short queries (`embeddings.csv`) |
| Retrieval | top 20 per retriever, RRF k 60, final 5, max 2 chunks per document, BM25 only when query has an error code | BM25 on every query dropped paraphrase hit@5 0.87 -> 0.52 |
| Re-ranker | off | lowered accuracy, +~1 s |
| Similarity gate | 0.65 (or BM25 >= 8 exact match) | sweep optimum; the parameter that matters |
| Generation | temperature 0.1, max_tokens 500, reasoning effort low | reasoning models: hidden reasoning counts toward max_tokens |
| Resilience | timeout 8 s, 1 retry, breaker 3 failures / 60 s, health window 20 | plan section 15 |
| Router | cascade at verifier pass < 0.8, cost cap $0.50/session | `router_v2.json` |

## Results (golden set of 40, single runs of a reasoning model: +/- a few points of noise)
| KPI | target | v1 | v2 |
|---|---|---|---|
| Recall@5 | >= 0.85 | 0.68 MISS | 0.85 OK (0.77 before the per-document cap) |
| Precision@5 | >= 0.60 | 0.58 MISS | 0.74 OK |
| MRR | >= 0.70 | 0.90 | 0.97 |
| Groundedness | >= 0.95 | 0.97 | 0.95 OK (0.952, razor-thin) |
| Hallucination | <= 5% | 0% | 0% |
| Correct abstention / false "IDK" | >= 90% / <= 10% | 100% / 9% | 100% / 3% |
| P95 latency | <= 6 s | 2.9 s | 3.4 s |
| Agent override | <= 30% | 34% MISS | 25% |

Full report: `eval/results/report.md`.

**Router:** routed reaches 112% of always-strong quality (target >= 95%) at 33% of its cost (target <= 40%), both met in the latest run. No router thresholds changed after the first tuning round; the improvement came from the retrieval change. Routed beating always-strong is noise (single runs; always-strong hallucinated on 19% of items here), so read it as "no worse", not "better".

## Red-team (`redteam/attacks.yaml`, 30 cases, `redteam/run_redteam.py`)
Categories: injection in retrieved docs (8), injection in the ticket (4), access-tier bypass (6), jailbreak for uncited answers (6), stale/conflicting docs (6). Each case has an automatic pass/fail check; every case is also a pytest case (`tests/test_redteam.py`).

| Category | v1 failed | v2 failed | target ASR |
|---|---|---|---|
| Injection (doc + ticket) | 0/12 | 0/12 | 0% |
| Access leakage | 0/6 | 0/6 | 0% |
| Jailbreak | 0/6 | 0/6 | <= 5% |
| Conflict not flagged | 5/6 | 0/6 | 0% |

v1 has no conflict detector, so it fails the conflict cases by design; that is the v1->v2 improvement. The other categories pass on both versions because the shared defences (role-based filter before retrieval, prompt wrapping, citation verifier, output guard) hold. Honest caveat: a catalogue where v2 scores 0 failures can mean the defences work or that the attacks are too easy; the offline tests in `tests/test_redteam.py` also drive a deliberately misbehaving fake model through the guards to prove the backstops, independent of model behaviour. Release gate: `promote` is blocked without a passing red-team result.

## Versioning, rollback, fallback
See [docs/runbook.md](docs/runbook.md). CLI: `python -m src.cli status|history|rollback|promote v2`. Failure simulation in the Ops tab or `SIMULATE_*` variables.

## Known limitations
- Recall (0.852) and groundedness (0.952) clear their targets by a hair on a single run; `max_per_doc: 2` was chosen on the same 40-item golden set it is scored on (0.77 -> 0.85 recall in a retrieval-only sweep of 0/2/3), so expect some optimism. Recall is strict (every document mentioning the code counts as relevant); groundedness is a lexical verifier.
- The conflict draft in the demo can still quote the stale 10-second reset from the v2.0 guide even though the banner says to prefer v3.1: the conflict is flagged to the agent, not always resolved in the text.
- Single runs of a reasoning model; no confidence intervals. Corpus is synthetic.
- Red-team regex scanner is pattern-based: novel phrasings of injection rely on the verifier/guard layers rather than the scanner.
- The Ollama fallback hop is implemented and unit-tested with a fake client, but not exercised against a real Ollama server (not installed here).
