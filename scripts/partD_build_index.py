"""Part D, task 2: build the retrieval index. One command rebuilds the persisted ChromaDB collection.

    PYTHONPATH=. python scripts/partD_build_index.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partD_build_index.py)

Indexes the string "<doc_id>: <text>" with normalised embeddings, stores it in a COSINE collection with metadata
{"category": <two letters after ZPOL->}, checks the index assertions and appends task 2 to reports/partD_support_assistant.md.
"""
import numpy as np

from app import retrieval as R
from src.report_util import upsert_section

REPORT = "reports/partD_support_assistant.md"

docs = R.load_corpus()
indexed = [d["indexed"] for d in docs]
n_docs = len(docs)

# ---- lengths and the chunking decision
len_text = max(len(d["text"]) for d in docs)
len_indexed = max(len(s) for s in indexed)
chunks_text = [len(R.recursive_split(d["text"], 300)) for d in docs]
chunks_idx = [len(R.recursive_split(s, 300)) for s in indexed]
assert all(c == 1 for c in chunks_text) and all(c == 1 for c in chunks_idx), "a document would be split"
print(f"documents={n_docs}  longest policy text={len_text} chars  longest indexed string={len_indexed} chars  "
      f"(chunk size 300 -> every document is one chunk, both ways)")

# ---- embeddings: same model for documents and queries, normalised
emb = R.load_embedder(indexed)
vecs = emb.encode(indexed)
assert vecs.shape == (n_docs, emb.dim), f"unexpected shape {vecs.shape}"
norms = np.linalg.norm(vecs, axis=1)
assert np.abs(norms - 1.0).max() < 1e-6, "vectors are not unit length"
print(f"embedder={emb.name}  dimension={emb.dim}  unit-length check passed (max |norm-1| = {np.abs(norms - 1).max():.2e})")

# ---- persisted cosine collection
col = R.build_collection(docs, emb, vecs)
count = col.count()
assert count == n_docs
retr = R.Retrievers(docs, emb, col)

# verify the collection really uses COSINE distance: distance must equal 1 - cosine similarity, not 2 - 2*cos
probe = "How long do refunds take for a cancelled order?"
q = emb.encode([probe])[0]
res = col.query(query_embeddings=[q.tolist()], n_results=5)
by_id = {d["doc_id"]: v for d, v in zip(docs, vecs)}
max_gap = max(abs(dist - (1.0 - float(np.dot(q, by_id[i])))) for i, dist in zip(res["ids"][0], res["distances"][0]))
assert max_gap < 1e-3, f"collection is not using cosine distance (gap {max_gap:.4f})"
print(f"collection '{R.COLLECTION}' count={count}; cosine-space check passed (max gap {max_gap:.2e})")

# ---- one metadata-filtered query: refund policies only
filt_q = "I cancelled my order, when do I get my money back?"
hits = retr.dense(filt_q, n=5, where={"category": "RF"})
print("Filtered query (category = RF):", filt_q)
for i, s in hits:
    print(f"   {i}  similarity={s:.4f}")
unfiltered = retr.dense(filt_q, n=3)

rows = "\n".join(f"| {i} | {1 - s:.4f} | {s:.4f} | {retr.text[i]} |" for i, s in hits)
unf_rows = "\n".join(f"| {i} | {s:.4f} |" for i, s in unfiltered)
upsert_section(REPORT, "task2", f"""## 2. Retrieval index

**What is indexed.** Every retriever and the guardrail use the string `"<doc_id>: <text>"` (for example `{indexed[0][:60]}...`), because customers
quote policy identifiers and the identifier is part of what they search for. The corpus has {n_docs} documents, built from `help_center.json`.

**Embeddings.** Model: **{emb.name}**, dimension **{emb.dim}**, normalised embeddings, the same model for documents and queries.
Asserted: the vector matrix has shape ({n_docs}, {emb.dim}) and every vector has unit length (largest deviation {np.abs(norms - 1).max():.1e}, limit 1e-6).
{"" if emb.name.startswith("sentence") else "**Note: the sentence-embedding model could not be loaded here, so a TF-IDF vector stand-in with cosine similarity is used and the dense column is labelled accordingly.**"}

**Chunking.** Longest document, in characters:

| Measure | Characters |
| --- | ---: |
| Policy text alone | {len_text} |
| Indexed string `<doc_id>: <text>` | {len_indexed} |

A recursive character splitter with chunk size 300 leaves all {n_docs} documents as a single chunk, for the policy text alone and for the indexed
string (asserted). So one document is one chunk. Splitting would only damage these policies: each is a short, self-contained statement of one rule, and cutting
it would separate a condition from its consequence (for example a time limit from the action it applies to), and the pieces would lose the policy identifier.

**Vector store.** A persisted ChromaDB collection `{R.COLLECTION}` (folder `chroma_store/`, listed in `.gitignore`) created with **cosine** distance
(Chroma's default is squared Euclidean), metadata `{{"category": <two letters after ZPOL->}}`. Chroma returns a distance; similarity = 1 - distance for the cosine collection.
Verified: for a probe query, each returned distance equals 1 minus the cosine similarity computed independently (largest gap {max_gap:.1e}).
`scripts/partD_build_index.py` rebuilds the collection with one command.

**Collection count: {count}.**

**Metadata-filtered query** (only refund policies, `where={{"category": "RF"}}`) for "{filt_q}":

| doc_id | cosine distance | similarity | indexed string |
| --- | ---: | ---: | --- |
{rows}

The same query without the filter returns, best first:

| doc_id | similarity |
| --- | ---: |
{unf_rows}
""")
print(f"Wrote task 2 section to {REPORT}")