# Part D: Support assistant: triage, retrieval-augmented answers, guardrails and evaluation

<!-- BEGIN task1 -->
## 1. Prompt-engineered ticket triage

**Backend:** `Qwen/Qwen2.5-0.5B-Instruct`, greedy decoding (`do_sample=False`), CPU.

**Prompts.** `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` each contain a role, the task, the six allowed labels
(refund, wrong_item, delivery_delay, payment_failure, food_quality, account), constraints (exactly one label) and the output format (JSON with one key, `category`); the few-shot prompt adds six worked examples,
one per category. The example texts are **absent from the evaluation sample by text** (asserted in `scripts/partD_triage_eval.py`, which compares the strings, not the ticket ids).
`classify_ticket(text, prompt)` in `app/triage.py` runs the model with greedy decoding, parses the JSON, validates the label against the six, and counts any unparsable or invalid output as an error.

**Evaluation set:** exactly the 100 tickets from `tickets.sample(100, random_state=42)` (78 distinct texts), the same for both prompts.

| Prompt | Accuracy | Invalid-output rate | Invalid outputs | Run time (s) |
| --- | ---: | ---: | ---: | ---: |
| zero-shot | 0.71 | 0.00 | 0 | 528 |
| few-shot | 0.80 | 0.00 | 0 | 791 |

Invalid outputs count as wrong in accuracy and recall.

**Zero-shot: per-class precision and recall**

| category | tickets | precision | recall |
| --- | --- | --- | --- |
| refund | 13 | 1.00 | 0.92 |
| wrong_item | 18 | 0.43 | 1.00 |
| delivery_delay | 18 | 1.00 | 0.83 |
| payment_failure | 23 | 0.81 | 0.91 |
| food_quality | 15 | 0.00 | 0.00 |
| account | 13 | 1.00 | 0.38 |

**Few-shot: per-class precision and recall**

| category | tickets | precision | recall |
| --- | --- | --- | --- |
| refund | 13 | 1.00 | 0.77 |
| wrong_item | 18 | 0.53 | 1.00 |
| delivery_delay | 18 | 1.00 | 0.83 |
| payment_failure | 23 | 0.85 | 1.00 |
| food_quality | 15 | 1.00 | 0.20 |
| account | 13 | 1.00 | 0.85 |

**Zero-shot confusion matrix** (rows = true category, columns = predicted; invalid outputs are not in the 6 x 6 matrix)

|  | pred refund | pred wrong_item | pred delivery_delay | pred payment_failure | pred food_quality | pred account |
| --- | --- | --- | --- | --- | --- | --- |
| true refund | 12 | 1 | 0 | 0 | 0 | 0 |
| true wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| true delivery_delay | 0 | 3 | 15 | 0 | 0 | 0 |
| true payment_failure | 0 | 2 | 0 | 21 | 0 | 0 |
| true food_quality | 0 | 15 | 0 | 0 | 0 | 0 |
| true account | 0 | 3 | 0 | 5 | 0 | 5 |

**Few-shot confusion matrix**

|  | pred refund | pred wrong_item | pred delivery_delay | pred payment_failure | pred food_quality | pred account |
| --- | --- | --- | --- | --- | --- | --- |
| true refund | 10 | 0 | 0 | 3 | 0 | 0 |
| true wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| true delivery_delay | 0 | 3 | 15 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| true food_quality | 0 | 12 | 0 | 0 | 3 | 0 |
| true account | 0 | 1 | 0 | 1 | 0 | 11 |

**What the few-shot examples changed**:

Adding six few-shot examples increased overall accuracy from 0.71 to 0.80 while maintaining an invalid-output rate of 0%, showing that the examples helped the model follow the labeling task more consistently without introducing formatting errors. The largest improvement was for the account category, whose recall increased from 0.38 to 0.85. This suggests that the examples clarified patterns that the model previously confused with payment-related or wrong-item complaints. Performance was not uniformly better, however: refund recall fell from 0.92 to 0.77, indicating that the examples shifted some decision boundaries and caused a small trade-off between categories. A limitation is that, although the six examples were not exact duplicates of evaluation tickets, they were derived from the same small pool of underlying complaint templates. Because the dataset contains only 30 base complaint patterns, some of the improvement may reflect familiarity with similar wording rather than a true improvement in generalisation to completely new customer requests.
<!-- END task1 -->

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

**Failure analyses**:

- **Q5** "The delivery partner is not picking up calls" (expected `ZPOL-DL-02`: "If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer."). Ranks: dense (all-MiniLM-L6-v2): 5, BM25 (keyword): miss, hybrid (RRF, k=60): 10, hybrid + cross-encoder: 6. 

**Cause:** This failure is primarily a **vocabulary mismatch** problem. The user describes the issue in everyday language ("not picking up calls"), while the policy uses operational terms such as "rider cannot be reached" and "re-assigns the order." Because there is little direct term overlap, BM25 cannot establish a strong lexical match, and the semantic retrievers only partially bridge the wording gap. **None of the four retrieval methods place the correct policy in the top three results**, making this the one failure that remains unresolved across all approaches. A likely solution would be a query-rewriting step or an alias dictionary that maps common customer language to the terminology used in policy documents.

- **Q1** "I never received the paneer roll I paid for, can I get compensated?" (expected `ZPOL-RF-01`: "Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app."). Ranks: dense (all-MiniLM-L6-v2): 2, BM25 (keyword): 8, hybrid (RRF, k=60): 3, hybrid + cross-encoder: 7.

**Cause:** This is a **vocabulary mismatch** rather than a missing policy term. The customer uses natural language such as "never received" and "compensated," whereas the policy is written using terms like "missing items" and "refunds." BM25 relies heavily on exact word overlap and therefore ranks the correct document poorly. Dense retrieval succeeds because it captures the underlying meaning of the request even when the wording differs. **Both the dense retriever and the hybrid RRF retriever recover the correct policy within the top three results**, showing the advantage of semantic matching for customer-facing queries.

- **Q10** "The dal was spoiled, until when can I complain?" (expected `ZPOL-QL-01`: "Food quality complaints must be raised within 2 hours of delivery with a written description of the problem."). Ranks: dense (all-MiniLM-L6-v2): 1, BM25 (keyword): miss, hybrid (RRF, k=60): 7, hybrid + cross-encoder: 1.

**Cause:** This is also a **vocabulary mismatch** problem. The policy refers to "food quality complaints" and a reporting window, while the customer asks whether "spoiled" food can still be reported. BM25 misses the document because key policy terms do not appear in the query. Semantic retrieval is much more effective because it recognizes that "spoiled food" and "food quality complaint" describe the same issue. **The dense retriever and the reranked hybrid approach both place the correct policy at rank 1**, demonstrating that semantic similarity is more important than exact word overlap in this case.

- **Q4** "My food came 40 minutes later than promised, do I get anything?" (expected `ZPOL-DL-01`: "If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet."). Ranks: dense (all-MiniLM-L6-v2): 6, BM25 (keyword): 1, hybrid (RRF, k=60): 3, hybrid + cross-encoder: 1.

**Cause:** This failure is best described as a **missing exact policy term** problem. The customer never mentions the policy concepts "delay credit" or "wallet credit," but does include important clues such as "40 minutes" and "later than promised." **Those overlapping terms provide enough lexical evidence for BM25 to retrieve the correct policy at rank 1. The hybrid and reranked approaches also succeed because they combine this keyword evidence with semantic information**. Unlike Q1 and Q10, the issue is not that the meaning is expressed differently; rather, the customer omits the specific compensation terminology used by the policy document.
<!-- END task3 -->
