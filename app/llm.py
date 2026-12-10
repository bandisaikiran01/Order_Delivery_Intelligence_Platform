"""Language-model backends for the support assistant (Part D, E).

Preferred: a local open-source model, Qwen 2.5 0.5B Instruct, run with Hugging Face transformers on CPU.
Fallback: a deterministic stub with the same interface (keyword rules etc.), which the brief allows when the machine
cannot run the model. The fallback is automatic if the model cannot be loaded, and every report records which
backend produced its numbers (llm.name).

Environment switches:
    ASSISTANT_LLM=stub      force the stub
    QWEN_DTYPE=float32      use float32 instead of bfloat16 (more RAM, sometimes faster on older CPUs)
"""
import json
import os
import re

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["refund", "wrong_item", "delivery_delay", "payment_failure", "food_quality", "account"]


class QwenLLM:
    is_stub = False
    name = MODEL_ID

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[os.environ.get("QWEN_DTYPE", "bfloat16")]
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)            # transformers 5.x
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)      # transformers 4.x
        self.model.eval()

    def generate(self, prompt, task="generic", max_new_tokens=32):
        """Deterministic greedy decoding: do_sample=False (no temperature, which would clash with sampling settings)."""
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, pad_token_id=self.tok.eos_token_id)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------- deterministic stub
TRIAGE_KEYWORDS = {
    "payment_failure": ["deducted", "debited", "charged", "payment", "declined", "wallet", "upi", "transaction"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["missing", "wrong", "different dish", "someone else", "not what i ordered"],
    "delivery_delay": ["late", "waiting", "rider", "arrived after", "increasing", "delayed", "not arrived"],
    "food_quality": ["tasted", "smelled", "hair", "soggy", "cold", "stale", "oily", "quality", "undercooked", "spoiled"],
    "account": ["otp", "log in", "login", "account", "phone number", "address", "password"],
}


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class StubLLM:
    """Deterministic stand-in: same generate(prompt, task, max_new_tokens) interface, no model, no randomness."""
    is_stub = True
    name = "deterministic stub (keyword rules)"

    def generate(self, prompt, task="generic", max_new_tokens=32):
        if task == "triage":
            return self._triage(prompt)
        if task == "answer":
            return self._answer(prompt)
        raise NotImplementedError(f"stub task '{task}' is added in a later step")

    def _answer(self, prompt):
        """The top retrieved policy text, verbatim (the first line of the context block)."""
        context = prompt.split("CONTEXT:", 1)[1].split("QUESTION:", 1)[0].strip()
        return context.splitlines()[0] if context else "I do not know."

    def _triage(self, prompt):
        ticket = prompt.rsplit("Ticket:", 1)[1].split("\nAnswer:")[0].strip().lower()
        hits = {lab: sum(k in ticket for k in kws) for lab, kws in TRIAGE_KEYWORDS.items()}
        best = max(hits.values())
        winners = [lab for lab, h in hits.items() if h == best and best > 0]
        if len(winners) == 1:
            return json.dumps({"category": winners[0]})
        # no clear keyword winner: if the prompt contains worked examples, copy the label of the most similar one
        examples = re.findall(r'Ticket: (.+)\nAnswer: \{"category": "(\w+)"\}', prompt)
        if examples:
            tw = _words(ticket)
            sims = [(len(tw & _words(t)) / max(len(tw | _words(t)), 1), lab) for t, lab in examples]
            return json.dumps({"category": max(sims)[1]})
        return json.dumps({"category": "unknown"})                # an invalid label: counted as an error downstream


_LLM = None


def get_llm():
    """Load the model once per process; fall back to the stub if it cannot be loaded."""
    global _LLM
    if _LLM is None:
        if os.environ.get("ASSISTANT_LLM", "auto").lower() == "stub":
            _LLM = StubLLM()
        else:
            try:
                _LLM = QwenLLM()
            except Exception as e:
                print(f"[llm] could not load {MODEL_ID} ({type(e).__name__}: {str(e)[:120]}); using the deterministic stub.")
                _LLM = StubLLM()
    return _LLM