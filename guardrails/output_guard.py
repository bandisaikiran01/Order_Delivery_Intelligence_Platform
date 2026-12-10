"""Output guard (Part D, task 5iii): mask personal data and remove links outside an allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}            # a link is kept only if its host is one of these or a subdomain of one

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")                         # sixteen digits, optional spaces or dashes
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?(?:\d{10}|\d{5}[ -]\d{5})(?!\d)")      # ten-digit mobile numbers
URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')]+", re.I)


def _allowed(url):
    host = (urlparse(url if "://" in url else "http://" + url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def sanitize(text):
    """Returns (clean_text, actions). Order matters: cards before phones (a card number contains ten-digit runs)."""
    actions = []
    for name, pattern, token in (("email masked", EMAIL, "[email removed]"), ("card number masked", CARD, "[card number removed]"),
                                 ("phone number masked", PHONE, "[phone number removed]")):
        text, n = pattern.subn(token, text)
        if n:
            actions.append(f"{name} x{n}")

    def drop(m):
        url = m.group(0).rstrip(".,;:!?")
        trailing = m.group(0)[len(url):]
        if _allowed(url):
            return m.group(0)
        actions.append("link removed")
        return "[link removed]" + trailing
    text = URL.sub(drop, text)
    return text, actions