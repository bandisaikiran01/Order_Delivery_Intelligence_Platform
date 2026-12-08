# Part D: Support assistant: triage, retrieval-augmented answers, guardrails and evaluation

<!-- BEGIN task2 -->
## 2. Retrieval index

**What is indexed.** Every retriever and the guardrail use the string `"<doc_id>: <text>"` (for example `ZPOL-RF-01: Refunds for wrong or missing items are approved ...`), because customers
quote policy identifiers and the identifier is part of what they search for. The corpus has 18 documents, built from `help_center.json`.

**Embeddings.** Model: **sentence-transformers/all-MiniLM-L6-v2**, dimension **384**, normalised embeddings, the same model for documents and queries.
Asserted: the vector matrix has shape (18, 384) and every vector has unit length (largest deviation 1.2e-07, limit 1e-6).


**Chunking.** Longest document, in characters:

| Measure | Characters |
| --- | ---: |
| Policy text alone | 130 |
| Indexed string `<doc_id>: <text>` | 142 |

A recursive character splitter with chunk size 300 leaves all 18 documents as a single chunk, for the policy text alone and for the indexed
string (asserted). So one document is one chunk. Splitting would only damage these policies: each is a short, self-contained statement of one rule, and cutting
it would separate a condition from its consequence (for example a time limit from the action it applies to), and the pieces would lose the policy identifier.

**Vector store.** A persisted ChromaDB collection `help_center` (folder `chroma_store/`, listed in `.gitignore`) created with **cosine** distance
(Chroma's default is squared Euclidean), metadata `{"category": <two letters after ZPOL->}`. Chroma returns a distance; similarity = 1 - distance for the cosine collection.
Verified: for a probe query, each returned distance equals 1 minus the cosine similarity computed independently (largest gap 3.0e-07).
`scripts/partD_build_index.py` rebuilds the collection with one command.

**Collection count: 18.**

**Metadata-filtered query** (only refund policies, `where={"category": "RF"}`) for "I cancelled my order, when do I get my money back?":

| doc_id | cosine distance | similarity | indexed string |
| --- | ---: | ---: | --- |
| ZPOL-RF-02 | 0.3697 | 0.6303 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| ZPOL-RF-03 | 0.4524 | 0.5476 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| ZPOL-RF-01 | 0.4894 | 0.5106 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |

The same query without the filter returns, best first:

| doc_id | similarity |
| --- | ---: |
| ZPOL-RF-02 | 0.6303 |
| ZPOL-RF-03 | 0.5476 |
| ZPOL-RF-01 | 0.5106 |
<!-- END task2 -->

<!-- BEGIN task3 -->
## 3. Retrieval strategies and measurement

Four retrievers over the 16 golden questions, each returning its top 10 and each indexing `"<doc_id>: <text>"`:

(a) **dense (all-MiniLM-L6-v2)**: cosine similarity from the Chroma collection (sentence-transformers/all-MiniLM-L6-v2, 384 dimensions).
(b) **BM25**: own implementation (term frequency, inverse document frequency, length normalisation; k1 = 1.5, b = 0.75) over tokens from
`re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes ['zpol', 'gc', '04']; only documents with a positive score are returned.
(c) **Hybrid**: reciprocal rank fusion of the dense top 10 and BM25 top 10, score = 1/(60 + dense rank) + 1/(60 + BM25 rank).
(d) **Re-ranked**: the hybrid top 10 re-ordered by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`.

**Rank of the expected document** (or miss if it is not in the top 10):

| # | expected_doc_id | dense (all-MiniLM-L6-v2) | BM25 (keyword) | hybrid (RRF, k=60) | hybrid + cross-encoder |
| --- | --- | --- | --- | --- | --- |
| 1 | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | ZPOL-DL-02 | 5 | miss | 10 | 6 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | miss | 7 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

**Hit Rate @3 and Mean Reciprocal Rank** (computed from the table above; MRR uses 1/rank, 0 for a miss):

| retriever | Hit Rate @3 | MRR |
| --- | --- | --- |
| dense (all-MiniLM-L6-v2) | 0.8125 | 0.8104 |
| BM25 (keyword) | 0.7500 | 0.6224 |
| hybrid (RRF, k=60) | 0.8750 | 0.7756 |
| hybrid + cross-encoder | 0.8750 | 0.8631 |

Best retriever by MRR: **hybrid + cross-encoder**. This retriever is used by the assistant in task 4.

**Failure analyses** (drafts generated from the data; rewrite them in your own words):

- **Q5** "The delivery partner is not picking up calls" (expected `ZPOL-DL-02`: "If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer."). Ranks: dense (all-MiniLM-L6-v2): 5, BM25 (keyword): miss, hybrid (RRF, k=60): 10, hybrid + cross-encoder: 6. Cause: **missing exact term / vocabulary mismatch**: the question shares no content word with the document. Outcome: **no retriever places it in the top 3** (a valid finding; a query rewrite or an alias list mapping everyday wording to the policy's terms would be the fix).
- **Q1** "I never received the paneer roll I paid for, can I get compensated?" (expected `ZPOL-RF-01`: "Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app."). Ranks: dense (all-MiniLM-L6-v2): 2, BM25 (keyword): 8, hybrid (RRF, k=60): 3, hybrid + cross-encoder: 7. Cause: **missing exact term / vocabulary mismatch**: the question shares no content word with the document. Outcome: fixed by dense (all-MiniLM-L6-v2), hybrid (RRF, k=60).
- **Q10** "The dal was spoiled, until when can I complain?" (expected `ZPOL-QL-01`: "Food quality complaints must be raised within 2 hours of delivery with a written description of the problem."). Ranks: dense (all-MiniLM-L6-v2): 1, BM25 (keyword): miss, hybrid (RRF, k=60): 7, hybrid + cross-encoder: 1. Cause: **missing exact term / vocabulary mismatch**: the question shares no content word with the document. Outcome: fixed by dense (all-MiniLM-L6-v2), hybrid + cross-encoder.
- **Q4** "My food came 40 minutes later than promised, do I get anything?" (expected `ZPOL-DL-01`: "If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet."). Ranks: dense (all-MiniLM-L6-v2): 6, BM25 (keyword): 1, hybrid (RRF, k=60): 3, hybrid + cross-encoder: 1. Cause: the question shares only ['minutes', 'promised', 'than'] with the document, so keyword evidence is thin. Outcome: fixed by BM25 (keyword), hybrid (RRF, k=60), hybrid + cross-encoder.
<!-- END task3 -->
