"""Retrieval building blocks for the support assistant (Part D, tasks 2 and 3).

Every retriever indexes the string "<doc_id>: <text>" because customers quote policy identifiers.
Dense retrieval: normalised sentence embeddings (all-MiniLM-L6-v2) in a persisted, COSINE ChromaDB collection;
if the model cannot be downloaded, a TF-IDF stand-in with the same unit-length interface is used and labelled as such.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHROMA_PATH = ROOT / "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOKEN_RE = re.compile(r"[a-z0-9]+")


# ------------------------------------------------------------------ corpus
def load_corpus():
    docs = json.load(open(DATA / "help_center.json", encoding="utf-8"))
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"          # the string every retriever and the guardrail use
        d["category"] = d["doc_id"].split("-")[1]              # ZPOL-GC-04 -> GC
    return docs


def load_golden():
    return json.load(open(DATA / "golden_set.json", encoding="utf-8"))


def tokenize(text):
    """Split on anything that is not a letter or digit: ZPOL-GC-04 -> zpol, gc, 04."""
    return TOKEN_RE.findall(text.lower())


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ", "")):
    """Minimal recursive character splitter: try the coarsest separator first, merge pieces up to chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    for i, sep in enumerate(separators):
        if sep == "":
            return [text[j:j + chunk_size] for j in range(0, len(text), chunk_size)]
        if sep not in text:
            continue
        chunks, cur = [], ""
        for part in text.split(sep):
            cand = part if not cur else cur + sep + part
            if len(cand) <= chunk_size:
                cur = cand
                continue
            if cur:
                chunks.append(cur)
            if len(part) > chunk_size:
                chunks.extend(recursive_split(part, chunk_size, separators[i + 1:]))
                cur = ""
            else:
                cur = part
        if cur:
            chunks.append(cur)
        return chunks
    return [text]


# ------------------------------------------------------------------ embedders (same model for documents and queries)
class SentenceEmbedder:
    label = "dense (all-MiniLM-L6-v2)"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)
        self.dim = int(self.model.get_embedding_dimension())
        self.name = EMBED_MODEL

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True), dtype=np.float32)


class TfidfEmbedder:
    """Fallback when the sentence-embedding model cannot be downloaded: unit-length TF-IDF vectors."""
    label = "dense (TF-IDF stand-in)"

    def __init__(self, fit_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True, sublinear_tf=True).fit(list(fit_texts))
        self.dim = len(self.vec.vocabulary_)
        self.name = "TF-IDF (fallback)"

    def encode(self, texts):
        return self.vec.transform(list(texts)).toarray().astype(np.float32)   # l2-normalised by default


def load_embedder(fit_texts):
    try:
        return SentenceEmbedder()
    except Exception as e:                                       # offline, blocked download, package missing...
        print(f"[retrieval] sentence-embedding model unavailable ({type(e).__name__}); using the TF-IDF stand-in.")
        return TfidfEmbedder(fit_texts)


# ------------------------------------------------------------------ ChromaDB (cosine space)
def get_client():
    import chromadb
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def build_collection(docs, embedder, vectors):
    client = get_client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    try:                                                         # newer Chroma
        col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    except Exception:                                            # older Chroma
        col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=[d["doc_id"] for d in docs], embeddings=[v.tolist() for v in vectors],
            documents=[d["indexed"] for d in docs], metadatas=[{"category": d["category"]} for d in docs])
    return col


def get_collection():
    return get_client().get_collection(COLLECTION)


# ------------------------------------------------------------------ BM25 (own implementation, Okapi form)
class BM25:
    """score(d, q) = sum over query terms t of idf(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b |d|/avgdl)),
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)), which is always positive."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(t) for t in texts]
        self.N = len(self.tokens)
        self.avgdl = sum(len(t) for t in self.tokens) / self.N
        self.tf = [{} for _ in self.tokens]
        self.df = {}
        for i, toks in enumerate(self.tokens):
            for w in toks:
                self.tf[i][w] = self.tf[i].get(w, 0) + 1
            for w in self.tf[i]:
                self.df[w] = self.df.get(w, 0) + 1

    def idf(self, w):
        n = self.df.get(w, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def scores(self, query):
        out = np.zeros(self.N)
        for w in tokenize(query):
            if w not in self.df:
                continue
            idf = self.idf(w)
            for i in range(self.N):
                f = self.tf[i].get(w, 0)
                if f:
                    dl = len(self.tokens[i])
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return out


# ------------------------------------------------------------------ fusion and the four retrievers
def rrf(rank_lists, k=60):
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1."""
    score = {}
    for lst in rank_lists:
        for r, doc_id in enumerate(lst, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + r)
    return sorted(score.items(), key=lambda t: -t[1])           # stable: ties keep first-seen order


class Retrievers:
    def __init__(self, docs, embedder, collection, reranker=None):
        self.docs, self.embedder, self.col, self.reranker = docs, embedder, collection, reranker
        self.ids = [d["doc_id"] for d in docs]
        self.text = {d["doc_id"]: d["indexed"] for d in docs}
        self.bm25 = BM25([d["indexed"] for d in docs])

    def dense(self, query, n=10, where=None):
        """Returns [(doc_id, cosine similarity)] best first; similarity = 1 - Chroma cosine distance."""
        q = self.embedder.encode([query])[0]
        res = self.col.query(query_embeddings=[q.tolist()], n_results=n, where=where)
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]

    def keyword(self, query, n=10):
        """BM25: only documents with a positive score."""
        s = self.bm25.scores(query)
        order = [i for i in np.argsort(-s, kind="stable") if s[i] > 0][:n]
        return [(self.ids[i], float(s[i])) for i in order]

    def hybrid(self, query, n=10, k=60):
        fused = rrf([[i for i, _ in self.dense(query, 10)], [i for i, _ in self.keyword(query, 10)]], k=k)
        return fused[:n]

    def reranked(self, query, n=10):
        cands = [i for i, _ in self.hybrid(query, 10)]
        if self.reranker is None:
            return [(i, 0.0) for i in cands][:n]                 # identical to the hybrid order
        scores = self.reranker.predict([(query, self.text[i]) for i in cands])
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [(cands[j], float(scores[j])) for j in order][:n]


def load_reranker():
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANK_MODEL), RERANK_MODEL
    except Exception as e:
        print(f"[retrieval] cross-encoder unavailable ({type(e).__name__}); re-ranked row will equal the hybrid row.")
        return None, None