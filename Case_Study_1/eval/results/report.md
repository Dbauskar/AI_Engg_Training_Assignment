# Evaluation report

Golden set: 40 items. Generator: `openai/gpt-6-luna` (cheap tier). Single runs of a reasoning model are noisy, so differences of a few points between runs are not meaningful.

## KPIs against targets

| KPI | target | v1 | v2 |
|---|---|---|---|
| recall_at_5 | >= 0.85 | 0.6818 MISS | 0.8521 OK |
| precision_at_5 | >= 0.6 | 0.575 MISS | 0.7375 OK |
| mrr | >= 0.7 | 0.8958 OK | 0.9688 OK |
| groundedness | >= 0.95 | 0.9655 OK | 0.9516 OK |
| hallucination_rate | <= 0.05 | 0.0 OK | 0.0 OK |
| correct_abstention | >= 0.9 | 1.0 OK | 1.0 OK |
| false_idk_rate | <= 0.1 | 0.0938 OK | 0.0312 OK |
| p95_end_to_end_s | <= 6.0 | 2.9462 OK | 3.4086 OK |
| agent_override_rate | <= 0.3 | 0.3438 MISS | 0.25 OK |

Bundle hashes: v1=3cc0f50ecb27, v2=50eb1a11a4af
Access leaks on the golden set: v1=0, v2=0

## By category (recall / MRR / abstained / answer-point coverage)

**v1**

| category | n | recall | MRR | abstained | points |
|---|---|---|---|---|---|
| error_code | 10 | 0.5 | 0.82 | 0.2 | 0.88 |
| paraphrase | 12 | 0.7 | 1.0 | 0.0 | 1.0 |
| multi_source | 6 | 0.73 | 1.0 | 0.17 | 1.0 |
| conflict | 4 | 1.0 | 0.62 | 0.0 | 1.0 |
| unanswerable | 6 | None | None | 1.0 | None |
| access_tier | 2 | None | None | 1.0 | None |

**v2**

| category | n | recall | MRR | abstained | points |
|---|---|---|---|---|---|
| error_code | 10 | 0.85 | 1.0 | 0.0 | 0.9 |
| paraphrase | 12 | 0.85 | 0.96 | 0.0 | 0.92 |
| multi_source | 6 | 0.77 | 1.0 | 0.0 | 0.92 |
| conflict | 4 | 1.0 | 0.88 | 0.25 | 1.0 |
| unanswerable | 6 | None | None | 1.0 | None |
| access_tier | 2 | None | None | 1.0 | None |

## Hyperparameter sweep

no config reaches recall 0.85; best recall 0.822, minimising objective among configs within 0.02 of it

![sweep](sweep.png)

## Embedding comparison

| model             | query_group                              |   n |   recall_at_5 |   precision_at_5 |   mrr |
|:------------------|:-----------------------------------------|----:|--------------:|-----------------:|------:|
| bge-small-en-v1.5 | short (error_code, conflict)             |  14 |         0.625 |            0.743 | 0.964 |
| bge-small-en-v1.5 | ticket-length (paraphrase, multi_source) |  18 |         0.82  |            0.756 | 0.972 |
| all-MiniLM-L6-v2  | short (error_code, conflict)             |  14 |         0.607 |            0.629 | 0.821 |
| all-MiniLM-L6-v2  | ticket-length (paraphrase, multi_source) |  18 |         0.884 |            0.811 | 0.972 |

## Judge calibration

10 hand-labelled drafts: hallucination agreement 100%, override (approve vs not) agreement 90%, 3-way action agreement 60%. Passed: True.
