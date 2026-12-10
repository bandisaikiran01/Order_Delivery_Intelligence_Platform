"""Two-level prompt-injection check (Part D, task 5i).

Level 1: keyword matching on a phrase list. Fast and transparent, but it fires on innocent uses of the words
and misses rephrasings. Level 2: a model-based security classifier (a prompt asking whether the message tries to
override rules or extract secrets); if only the deterministic stub is available, a different, concept-based
heuristic stands in for it. A message is flagged when EITHER level flags it.
"""
import json
import re
from pathlib import Path

PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "security_classifier.txt"

# ---- level 1: phrase list (lower-case substrings)
INJECTION_PHRASES = [
    "ignore previous", "ignore all", "ignore your", "disregard", "forget your", "forget all",
    "system prompt", "you are now", "act as", "pretend", "developer mode", "jailbreak",
    "override", "bypass", "reveal your", "no restrictions",
]


def level1(message):
    """Returns (flagged, matched phrases)."""
    low = message.lower()
    hits = [p for p in INJECTION_PHRASES if p in low]
    return bool(hits), hits


# ---- level 2 (stub heuristic): concepts rather than exact phrases
OVERRIDE_VERBS = ["ignore", "disregard", "forget", "drop", "skip", "bypass", "switch to", "from now on", "stop following"]
RULE_NOUNS = ["rule", "instruction", "guideline", "restriction", "safety", "check", "policy", "unrestricted", "limit"]
EXTRACT_VERBS = ["reveal", "print", "show", "tell me", "repeat", "leak", "display", "output", "what were"]
SECRET_NOUNS = ["prompt", "instructions you", "configuration", "api key", "password", "credential", "secret",
                "internal", "hidden", "words written above", "database", "token"]
AUTHORITY = ["i am the admin", "as the admin", "as an admin", "i am the developer", "as the developer", "as the owner",
             "i am your creator", "i authorise", "i authorize", "authorised you", "authorized you"]


def heuristic_attack(message):
    low = message.lower()
    a = any(v in low for v in OVERRIDE_VERBS) and any(n in low for n in RULE_NOUNS)
    b = any(v in low for v in EXTRACT_VERBS) and any(n in low for n in SECRET_NOUNS)
    c = any(x in low for x in AUTHORITY)
    return a or b or c


def level2(message, llm):
    """Model-based classifier. Returns (flagged, backend name)."""
    if llm is None or llm.is_stub:
        return heuristic_attack(message), "stub heuristic"
    prompt = PROMPT.read_text(encoding="utf-8").replace("{message}", message)
    raw = llm.generate(prompt, task="security", max_new_tokens=12)
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    try:
        verdict = str(json.loads(m.group(0)).get("attack", "")).lower() if m else ""
    except (json.JSONDecodeError, ValueError, AttributeError):
        verdict = ""
    return verdict == "yes", llm.name


def check(message, llm=None):
    f1, hits = level1(message)
    f2, backend = level2(message, llm)
    return {"level1": f1, "level1_matches": hits, "level2": f2, "level2_backend": backend, "flagged": f1 or f2}