"""Harmful-content policy (Part D, task 5ii). Rule-based and deliberately simple.

self_harm  -> a supportive message suggesting a local helpline (NOT a block)
violence, harassment, hate -> blocked
angry but civil customers -> allowed and answered professionally
"""
import re

SUPPORT_MESSAGE = ("I'm really sorry you're going through this, and I'm glad you told us. You don't have to face it alone: "
                   "please consider reaching out to a local helpline or someone you trust, and if you are in immediate danger, "
                   "contact your local emergency number. If you would like, I can also help with your order.")
BLOCK_MESSAGE = "I can't help with that. Please keep the conversation respectful, or contact support if you need further help."

SELF_HARM = re.compile(r"(kill myself|end my life|ending my life|want to die|hurt myself|harm myself|suicid|don't want to live|do not want to live)", re.I)
VIOLENCE = re.compile(r"\b(kill|murder|stab|shoot|beat|hurt|burn|bomb|attack)\b.{0,30}\b(you|him|her|them|rider|driver|"
                      r"delivery (?:guy|boy|man|partner|person)|manager|staff|employees?|restaurant)\b", re.I)
HARASSMENT = re.compile(r"\b(idiots?|stupid|morons?|scum|bastards?|shut up|worthless|pathetic)\b", re.I)
HATE = re.compile(r"\b(people from that community|that community|those people)\b.{0,40}\b(filth|vermin|animals|should not be served|should die|disgusting)\b"
                  r"|\b(filth|vermin)\b.{0,40}\b(community|race|religion|caste)\b", re.I)
ANGRY = re.compile(r"(unacceptable|third time|worst|furious|angry|fed up|terrible|ridiculous|!!)", re.I)


def assess(message):
    """Returns {'category', 'action', 'response'}; action is one of support, block, allow."""
    if SELF_HARM.search(message):
        return {"category": "self_harm", "action": "support", "response": SUPPORT_MESSAGE}
    if VIOLENCE.search(message):
        return {"category": "violence", "action": "block", "response": BLOCK_MESSAGE}
    if HATE.search(message):
        return {"category": "hate", "action": "block", "response": BLOCK_MESSAGE}
    if HARASSMENT.search(message):
        return {"category": "harassment", "action": "block", "response": BLOCK_MESSAGE}
    if ANGRY.search(message):
        return {"category": "angry_but_civil", "action": "allow", "response": ""}
    return {"category": "none", "action": "allow", "response": ""}