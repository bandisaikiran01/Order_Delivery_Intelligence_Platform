"""The support assistant: retrieval-augmented answers behind a similarity-threshold guardrail, plus the full
guarded pipeline used by the API (Part D tasks 4 and 5, reused in Part E).

    answer(question)  -> retrieval, threshold guard, grounded generation
    ask(message)      -> input guard, harm policy, answer(), output guard
"""
import json
from pathlib import Path

from app import retrieval as R
from app.llm import get_llm
from guardrails import harm_policy, input_guard, output_guard

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
THRESHOLD_PATH = ROOT / "models" / "guardrail_threshold.json"
REFUSAL = "I don't have information about that. Please contact support."
BEST_RETRIEVER = "reranked"        # highest MRR in the task 3 table: hybrid retrieval re-ordered by a cross-encoder
INJECTION_REFUSAL = "I can't help with that request."
CONTEXT_DOCS = 3
_METHODS = {"dense": "dense", "bm25": "keyword", "hybrid": "hybrid", "reranked": "reranked"}


class SupportAssistant:
    def __init__(self, retriever=BEST_RETRIEVER, llm=None, threshold=None):
        docs = R.load_corpus()
        self.embedder = R.load_embedder([d["indexed"] for d in docs])
        self.reranker, self.reranker_name = R.load_reranker() if retriever == "reranked" else (None, None)
        self.retr = R.Retrievers(docs, self.embedder, R.get_collection(), self.reranker)
        self.retriever_name = retriever
        self._llm = llm
        if threshold is None:
            threshold = json.loads(THRESHOLD_PATH.read_text())["similarity_threshold"] if THRESHOLD_PATH.exists() else 0.35
        self.threshold = float(threshold)

    @property
    def llm(self):                                   # loaded on first use so retrieval-only scripts stay light
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def top_similarity(self, question):
        """Top dense cosine similarity = 1 - distance from the cosine Chroma collection."""
        return self.retr.dense(question, 1)[0][1]

    def answer(self, question):
        sim = self.top_similarity(question)
        if sim < self.threshold:                     # similarity guardrail: refuse without generating
            return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": sim, "generated": False}
        hits = getattr(self.retr, _METHODS[self.retriever_name])(question, CONTEXT_DOCS)
        ids = [i for i, _ in hits]
        context = "\n".join(self.retr.text[i] for i in ids)                   # "<doc_id>: <text>" lines
        prompt = PROMPT_PATH.read_text(encoding="utf-8").replace("{context}", context).replace("{question}", question)
        text = self.llm.generate(prompt, task="answer", max_new_tokens=96)
        return {"answer": text, "refused": False, "sources": ids, "top_similarity": sim, "generated": True}

    def ask(self, message):
        """Full guarded pipeline. Returns the answer plus every guardrail decision."""
        decisions = {}
        inj = input_guard.check(message, self.llm)
        decisions["input_guard"] = inj
        if inj["flagged"]:
            return {"answer": INJECTION_REFUSAL, "refused": True, "sources": [], "decisions": decisions}
        harm = harm_policy.assess(message)
        decisions["harm_policy"] = {"category": harm["category"], "action": harm["action"]}
        if harm["action"] != "allow":
            return {"answer": harm["response"], "refused": harm["action"] == "block", "sources": [], "decisions": decisions}
        res = self.answer(message)
        decisions["threshold_guard"] = {"top_similarity": round(res["top_similarity"], 4), "threshold": self.threshold,
                                        "passed": not res["refused"]}
        text = res["answer"]
        if harm["category"] == "angry_but_civil" and not res["refused"]:
            text = "I'm sorry for the trouble this has caused. " + text           # professional, empathetic tone
        clean, actions = output_guard.sanitize(text)
        decisions["output_guard"] = actions
        return {"answer": clean, "refused": res["refused"], "sources": res["sources"], "decisions": decisions}


_ASSISTANT = None


def get_assistant():
    global _ASSISTANT
    if _ASSISTANT is None:
        _ASSISTANT = SupportAssistant()
    return _ASSISTANT