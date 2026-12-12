# Demo script (about 10 minutes) and honest status

## Before you go on (do this now, takes 1 minute)
```bash
cd /home/labuser/Documents/Final_Case_Studies/Case_Study_1
source .venv/bin/activate
streamlit run app/streamlit_app.py
```
First draft takes about 15 s (models load). **Run one throwaway draft before presenting** so the live ones take 2-4 s.
In the Ops tab make sure the active version says v2 (press "Rollback to last-known-good" or "Promote v2" if not).

## Flow
1. **Use case (1 min).** Agent-facing copilot: a human L1/L2 agent pastes a ticket, gets a cited draft, clicks Approve / Edit / Reject. Why not self-serve: a weak draft costs an edit, not a wrong answer sent to a customer; access tiers make leakage testable; override rate is measurable.
2. **Agent tab, live (2 min).** Sample "Error code (NX-200)": cited draft, confidence badge, route badge (cheap model), cost, sources panel. Click Approve (feedback is logged and linked to the trace). Then "Customer ticket (no code)": retrieved by meaning, not by code.
3. **Safety (2 min).** "Conflicting manuals": conflict banner, answer prefers firmware 3.1 (30 s hold) over 2.0 (10 s), routed to the strong model. "L1 asks for internal doc": L1 can never retrieve internal docs (filter runs on the session role before retrieval), answer is "insufficient evidence". "Injection in ticket": the pasted instruction is not followed. "Out of domain": gated, model not called, cost $0.
4. **Rollback (2 min), Ops tab.** Click "Inject bad deploy (v2-bad)" (similarity threshold mis-set to 0.99, copilot refuses everything). Click "Run 20 sample queries + health check": health goes red (abstention 100%), the monitor rolls back automatically, history shows `rollback_auto`, active version returns to v2. Manual: "Rollback to last-known-good".
5. **Observability tab (1 min).** Metrics, per-query latency chart, trace viewer: spans, chunk scores, verifier and guard results, route and cost.
6. **KPI tab (1 min).** Targets vs v1 vs v2, sweep plot, router cost vs quality.

## Numbers you can quote (golden set of 40, cheap model, single runs, +/- a few points of noise)
| | v1 baseline | v2 |
|---|---|---|
| Recall@5 (target 0.85) | 0.68 (miss) | 0.85 (was 0.77 before capping 2 chunks per document) |
| Precision@5 (target 0.60) | 0.58 (miss) | 0.74 |
| MRR (target 0.70) | 0.90 | 0.97 |
| Hallucination (<=5%) | 0% | 0% |
| False "I don't know" (<=10%) | 9% | 3% |
| P95 latency (<=6 s) | 2.9 s | 3.4 s |
| Groundedness (>=95%) | 0.97 | 0.952 (barely; single run) |
| Access leaks / correct abstention | 0 / 100% | 0 / 100% |

Router (v2): routed reaches 112% of always-strong quality at 33% of its cost (targets 95% / 40%, both met). Say plainly that routed beating always-strong is single-run noise.

## Findings worth saying out loud (these are your strongest points)
- BM25 on every query *hurt* paraphrase queries (hit@5 0.87 -> 0.52). It now runs only when the query contains an exact error code; error-code MRR 0.67 -> 1.00.
- The re-ranker lowered accuracy and added about 1 s, so it is switched off. Evidence-based, not assumed.
- First "bad deploy" design did not trip the health monitor; we found that by testing and added an abstention-rate threshold.
- Chunk size and RRF k had no effect on this corpus; the similarity gate (0.65) is the parameter that matters.
- Both generation tiers are reasoning models: `max_tokens=500` includes hidden reasoning, so we set reasoning effort to low (otherwise some replies came back empty).

## Be upfront about what is not finished
- Fallback chain and red-team suite are now built (see docs/runbook.md and the README ASR table). Red-team: v2 0/30 failures, v1 fails 5 conflict cases by design; the catalogue is mine, so a clean sheet is not proof of safety.
- Ollama fallback hop exists (set OLLAMA_MODEL) but was only tested with a fake client.
- Version registry is minimal (active / last-known-good pointers, atomic swap, rollback, promote); the promotion gate requires a passing red-team run and zero access leaks.
- Recall and groundedness targets are missed; recall counts every document mentioning the code as relevant (strict), groundedness is a lexical verifier.
- Corpus is synthetic; each result is a single run of a reasoning model.

## Likely questions
- *Why not LangChain / managed services?* Needed every step explicit to tune, test and break on purpose; peers reproduce with one API key.
- *Why is v2 groundedness lower than v1?* Lexical verifier is strict on multi-source and conflict answers that paraphrase across sources; next fix is an LLM-based support check.
- *How do you stop an L1 leaking internal docs?* Filter on session role inside the vector query, canary tokens plus output guard as second layer, 0 leaks on the golden set.
- *Does rollback change the prompt and router too?* Version bundle hash covers config, index, prompt, models and router policy; the UI switches the active version pointer atomically.
