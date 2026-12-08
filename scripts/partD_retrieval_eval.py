"""Part D, task 3: compare four retrievers over the 16 golden questions.

(a) dense (cosine, Chroma)  (b) BM25 over letter-and-digit tokens  (c) hybrid = reciprocal rank fusion, k = 60,
(d) the hybrid top 10 re-ordered by a cross-encoder.  Run scripts/partD_build_index.py first.

    PYTHONPATH=. python scripts/partD_retrieval_eval.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partD_retrieval_eval.py)
"""
import json

import numpy as np
import pandas as pd

from app import retrieval as R
from src.report_util import upsert_section

REPORT = "reports/partD_support_assistant.md"
STOP = set("a an the i my me to of in on for is are do does did can could how what when where which it its and or was were be been "
           "if at by from with this that there their they we you your our as so no not any".split())

docs, golden = R.load_corpus(), R.load_golden()
emb = R.load_embedder([d["indexed"] for d in docs])
vecs = emb.encode([d["indexed"] for d in docs])
col = R.get_collection()
assert col.count() == len(docs), "collection is stale: run scripts/partD_build_index.py"
reranker, rerank_name = R.load_reranker()
retr = R.Retrievers(docs, emb, col, reranker)
text_of = {d["doc_id"]: d["text"] for d in docs}

names = [emb.label, "BM25 (keyword)", "hybrid (RRF, k=60)", "hybrid + cross-encoder" if reranker else "hybrid + cross-encoder (= hybrid, none available)"]
fns = [lambda q: retr.dense(q, 10), lambda q: retr.keyword(q, 10), lambda q: retr.hybrid(q, 10), lambda q: retr.reranked(q, 10)]

ranks = {n: [] for n in names}
tops = {n: [] for n in names}
for g in golden:
    for n, fn in zip(names, fns):
        ids = [i for i, _ in fn(g["question"])]
        tops[n].append(ids)
        ranks[n].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)

def show(r):
    return "miss" if r is None else str(r)

table = pd.DataFrame({"#": range(1, len(golden) + 1), "expected_doc_id": [g["expected_doc_id"] for g in golden],
                      **{n: [show(r) for r in ranks[n]] for n in names}})
metrics = pd.DataFrame([[n, float(np.mean([r is not None and r <= 3 for r in ranks[n]])),
                         float(np.mean([1.0 / r if r else 0.0 for r in ranks[n]]))] for n in names],
                       columns=["retriever", "Hit Rate @3", "MRR"])
print(table.to_string(index=False)); print(metrics.round(4).to_string(index=False))
best = metrics.sort_values(["MRR", "Hit Rate @3"], ascending=False).iloc[0]["retriever"]
print("Best retriever by MRR:", best)

# ---- failure analyses: questions where some retriever puts the expected document outside the top 3
fail = []
for k, g in enumerate(golden):
    bad = [n for n in names if ranks[n][k] is None or ranks[n][k] > 3]
    if bad:
        fail.append((k, g, bad))
if len(fail) < 2:                                            # none (or one) exists: take the lowest-ranked questions
    order = sorted(range(len(golden)), key=lambda k: -max((ranks[n][k] or 99) for n in names[:2]))
    fail = [(k, golden[k], []) for k in order[:2]]
fail.sort(key=lambda t: -len(t[2]))
analyses = []
for k, g, bad in fail[:max(2, min(4, len(fail)))]:
    exp = g["expected_doc_id"]
    q_terms = {w for w in R.tokenize(g["question"]) if w not in STOP}
    d_terms = set(R.tokenize(retr.text[exp]))
    shared = sorted(q_terms & d_terms)
    cause = ("**missing exact term / vocabulary mismatch**: the question shares no content word with the document"
             if not shared else f"the question shares only {shared} with the document, so keyword evidence is thin")
    rk = ", ".join(f"{n}: {show(ranks[n][k])}" for n in names)
    fixers = [n for n in names if ranks[n][k] is not None and ranks[n][k] <= 3]
    fixed = ("fixed by " + ", ".join(fixers)) if fixers else "**no retriever places it in the top 3** (a valid finding; a query rewrite or an alias list mapping everyday wording to the policy's terms would be the fix)"
    analyses.append(f"- **Q{k + 1}** \"{g['question']}\" (expected `{exp}`: \"{text_of[exp]}\"). Ranks: {rk}. Cause: {cause}. Outcome: {fixed}.")

# ---- BM25 tokenisation evidence and RRF check (documents the design choices)
tok = R.tokenize("ZPOL-GC-04")
assert tok == ["zpol", "gc", "04"]
assert abs(R.rrf([["x"], ["x"]], 60)[0][1] - 2 / 61) < 1e-12

def md_table(df, floatfmt="{:.4f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


rerank_text = (f"the cross-encoder `{rerank_name}`" if reranker else
               "a cross-encoder; **none could be downloaded or run here, so, as the brief allows, row (d) is reported identical to row (c)**")
upsert_section(REPORT, "task3", f"""## 3. Retrieval strategies and measurement

Four retrievers over the 16 golden questions, each returning its top 10 and each indexing `"<doc_id>: <text>"`:

(a) **{names[0]}**: cosine similarity from the Chroma collection ({emb.name}, {emb.dim} dimensions).
(b) **BM25**: own implementation (term frequency, inverse document frequency, length normalisation; k1 = 1.5, b = 0.75) over tokens from
`re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes {tok}; only documents with a positive score are returned.
(c) **Hybrid**: reciprocal rank fusion of the dense top 10 and BM25 top 10, score = 1/(60 + dense rank) + 1/(60 + BM25 rank).
(d) **Re-ranked**: the hybrid top 10 re-ordered by {rerank_text}.

**Rank of the expected document** (or miss if it is not in the top 10):

{md_table(table)}

**Hit Rate @3 and Mean Reciprocal Rank** (computed from the table above; MRR uses 1/rank, 0 for a miss):

{md_table(metrics)}

Best retriever by MRR: **{best}**. This retriever is used by the assistant in task 4.

**Failure analyses** (drafts generated from the data; rewrite them in your own words):

""" + "\n".join(analyses) + "\n")
print("\nFailure analyses:"); print("\n".join(analyses))
print(f"Wrote task 3 section to {REPORT}")