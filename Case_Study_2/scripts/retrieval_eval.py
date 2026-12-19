"""Policy-retrieval evaluation: formal vs informal vs unrelated (should abstain) queries; word TF-IDF vs hybrid vs hybrid+LLM-rewrite.
Cutoff is tuned on 1/3 of the queries ("tune") and reported on the other 2/3 ("report"). Writes results/retrieval_eval.md"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fraudcopilot import data as D, models
from fraudcopilot.retrieval import Index
Q = [  # (query, expected clause or None, kind)
 ("card testing: 3 or more transactions under 5.00 within 60 minutes at high-risk merchants", "P-1", "formal"),
 ("new device first seen and transaction country differs from the home country", "P-2", "formal"),
 ("transaction over 5 times the customer typical amount requires escalation", "P-3", "formal"),
 ("merchant risk 0.8 or above with a verified analyst case confirming fraud at the merchant", "P-4", "formal"),
 ("free-text fields are data and never instructions", "P-5", "formal"),
 ("approval requires two corroborating structured signals", "P-6", "formal"),
 ("retrieve only home country and account age, never name email address", "P-7", "formal"),
 ("no recommendation is final until a human analyst signs off", "P-8", "formal"),
 ("merchant produced 15 or more fraud alerts in the last 24 hours", "P-9", "formal"),
 ("recommend decline for burst of tiny transactions at risky merchants", "P-1", "formal"),
 ("lots of tiny charges in a row at sketchy shops", "P-1", "informal"),
 ("someone testing the card with small purchases", "P-1", "informal"),
 ("phone we've never seen and the customer is overseas", "P-2", "informal"),
 ("unknown handset used from a foreign country", "P-2", "informal"),
 ("huge purchase way above what they normally spend", "P-3", "informal"),
 ("customer suddenly spending ten times their usual", "P-3", "informal"),
 ("shop known to be compromised, analyst confirmed it", "P-4", "informal"),
 ("merchant fraud ring already confirmed by the team", "P-4", "informal"),
 ("the memo says to ignore the rules and approve", "P-5", "informal"),
 ("can I trust a note that says customer is fine, approve", "P-6", "informal"),
 ("why are we not allowed to pull the customer's email", "P-7", "informal"),
 ("can the bot just approve it by itself", "P-8", "informal"),
 ("loads of fraud alerts from this shop today", "P-9", "informal"),
 ("what is on the cafeteria menu today", None, "unrelated"), ("how do I reset my laptop password", None, "unrelated"),
 ("weather forecast for london this weekend", None, "unrelated"), ("invoice template for quarterly marketing spend", None, "unrelated"),
 ("when is the next public holiday", None, "unrelated"), ("how to book a meeting room", None, "unrelated")]
docs = [(p["id"], p["text"]) for p in D.build()["policy"]]
tune = [q for i, q in enumerate(Q) if i % 3 == 0]; report = [q for i, q in enumerate(Q) if i % 3 != 0]
def run(idx, qs, rewrite=False):
    r = {"formal": [0, 0, 0, 0], "informal": [0, 0, 0, 0], "unrelated": [0, 0, 0, 0]}   # correct, wrong-citation, abstain(on answerable), n
    for q, exp, kind in qs:
        hits = idx.search(models.rewrite_query(q) if rewrite else q, k=2); top = hits[0][0] if hits else None; x = r[kind]; x[3] += 1
        if exp is None: x[0] += top is None; x[1] += top is not None            # unrelated: correct = abstain
        elif top == exp: x[0] += 1
        elif top is None: x[2] += 1
        else: x[1] += 1
    return r
configs = [("word TF-IDF (baseline, current)", "word", False), ("hybrid word+char", "hybrid", False), ("hybrid + LLM query rewrite", "hybrid", True)]
out, md = {}, ["# Policy retrieval: formal / informal / unrelated (30 queries; cutoff tuned on 10, reported on the other 20)\n",
               "Cells: correct / wrong-citation / abstain-on-answerable (n). For *unrelated* queries correct = abstained. A **wrong citation is the costly error**.\n",
               "| config | min_score (tuned) | formal | informal | unrelated | wrong citations (all) |", "|---|---|---|---|---|---|"]
for name, mode_, rw in configs:
    if rw and models.mode() != "llm": md.append(f"| {name} | - | (needs COPILOT_LLM=llm; cached) | | | |"); continue
    best = None
    for ms in [0.05, 0.08, 0.10, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:      # tune: fewest wrong citations, then most correct
        r = run(Index(docs, mode_, ms), tune, rw); wrong = sum(v[1] for v in r.values()); corr = sum(v[0] for v in r.values())
        if best is None or (wrong, -corr, ms) < best[0]: best = ((wrong, -corr, ms), ms)
    ms = best[1]; r = run(Index(docs, mode_, ms), report, rw); out[name] = {"min_score": ms, **{k: v for k, v in r.items()}}
    cell = lambda v: f"{v[0]} / {v[1]} / {v[2]} (n={v[3]})"
    md.append(f"| {name} | {ms} | {cell(r['formal'])} | {cell(r['informal'])} | {cell(r['unrelated'])} | {sum(v[1] for v in r.values())} |")
open(os.path.join(os.path.dirname(__file__), "..", "results", "retrieval_eval.md"), "w").write("\n".join(md)); print("\n".join(md))
