# Runbook: rollback, fallback, health

All state lives in `versions/registry.json` (active + last_known_good pointers, history) and `logs/*.jsonl` (traces, events, feedback).

## Versions
| Command | Effect |
|---|---|
| `python -m src.cli status` | show active and last-known-good version |
| `python -m src.cli history` | full promote/rollback history |
| `python -m src.cli rollback` | swap active back to last-known-good (event `rollback_manual`) |
| `python -m src.cli promote v2` | promote, but only if the gate passes: a passing red-team run (`redteam/results/<v>.json`) and zero access leaks in the latest golden-set eval. `--force` bypasses and is logged. A blocked promotion logs `promote_blocked`. |

UI: Ops tab (Rollback, Promote, Inject bad deploy). The pointer swap is atomic (write temp file, `os.replace`); in-flight queries finish on the version they started with, and every trace records its version and bundle hash.

## Automatic rollback
Health monitor (`configs/health.yaml`) looks at the last 20 traces of the active version. Breach of any threshold rolls back and logs `rollback_auto`:
verifier pass rate < 0.85, fallback rate > 30%, P95 > 8 s, output-guard blocks > 2, abstention rate > 50%.
Demo: Ops -> "Inject bad deploy (v2-bad)" -> "Run 20 sample queries + health check".

## Fallback chain
| Failure | Detected by | What happens | Agent sees | Event |
|---|---|---|---|---|
| Primary model: timeout (8 s), 5xx, 429, empty reply | exception at the call site | retry once, then the cross-provider fallback of the same tier | "Fallback model used" | `fallback_llm` |
| Fallback model also fails | exception | extractive draft: top 3 excerpts quoted with citations, no LLM | "Auto-draft unavailable - source excerpts" | `fallback_extractive` |
| Vector store fails / times out | exception | BM25-only retrieval (needs a strong keyword hit or it abstains) | "Keyword-only retrieval" | `fallback_bm25` |
| Nothing retrievable | exception | insufficient-evidence reply, escalate | insufficient evidence | `fallback_none` |
| Re-ranker fails | exception | RRF order, top 3 | (none) | `fallback_rerank` |
| 3 consecutive failures of a model | circuit breaker | model skipped for 60 s, then one trial call | breaker state in Ops tab | `breaker_skip` |

Safety on every path: fallback text still passes the citation verifier and the output guard (extractive text is fed through the same `make_draft`).

Simulate: Ops tab -> "Failure simulation", or set `SIMULATE_LLM_FAILURE=primary|all`, `SIMULATE_RETRIEVER_TIMEOUT=1`, `SIMULATE_RERANK_FAILURE=1`. These raise inside the real call sites, so the real detection code runs.

## Confirm in traces
`logs/traces.jsonl`: `fallback_events`, `circuit_state`, `route.attempts` (each model tried). `logs/events.jsonl`: promote/rollback/fallback events.
Recover: clear the simulation variables; breakers close on the first successful call after the 60 s cool-down.
