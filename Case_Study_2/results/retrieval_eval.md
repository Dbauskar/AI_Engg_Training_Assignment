# Policy retrieval: formal / informal / unrelated (30 queries; cutoff tuned on 10, reported on the other 20)

Cells: correct / wrong-citation / abstain-on-answerable (n). For *unrelated* queries correct = abstained. A **wrong citation is the costly error**.

| config | min_score (tuned) | formal | informal | unrelated | wrong citations (all) |
|---|---|---|---|---|---|
| word TF-IDF (baseline, current) | 0.2 | 6 / 0 / 0 (n=6) | 4 / 0 / 5 (n=9) | 4 / 0 / 0 (n=4) | 0 |
| hybrid word+char | 0.25 | 6 / 0 / 0 (n=6) | 5 / 0 / 4 (n=9) | 4 / 0 / 0 (n=4) | 0 |
| hybrid + LLM query rewrite | - | (needs COPILOT_LLM=llm; cached) | | | |