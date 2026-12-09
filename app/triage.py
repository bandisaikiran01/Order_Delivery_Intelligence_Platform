"""Prompt-engineered ticket triage (Part D, task 1)."""
import json
import re
from pathlib import Path

from app.llm import LABELS, get_llm

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt(name):
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def parse_label(raw):
    """Parse the model output as JSON and validate the label. Anything unparsable or outside the six labels is invalid."""
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    label = obj.get("category") if isinstance(obj, dict) else None
    return label if isinstance(label, str) and label in LABELS else None


def classify_ticket(text, prompt, llm=None):
    """Run the model with deterministic greedy decoding on one ticket.
    Returns {"category": label or None, "valid": bool, "raw": raw model output}; invalid outputs count as errors."""
    llm = llm or get_llm()
    raw = llm.generate(prompt.replace("{ticket}", text), task="triage", max_new_tokens=24)   # replace, not format: the JSON has braces
    label = parse_label(raw)
    return {"category": label, "valid": label is not None, "raw": raw}