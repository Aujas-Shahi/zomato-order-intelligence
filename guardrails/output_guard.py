"""Output guardrail: mask personal data and strip links whose domain is not allow-listed."""
from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}          # a link to this domain or any of its sub-domains is kept

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")                 # 16 digits, optional separators
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")   # Indian ten-digit mobile
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.I)


def _domain(url: str) -> str:
    u = url if "://" in url else "http://" + url
    return (urlparse(u).hostname or "").lower()


def _allowed(url: str) -> bool:
    d = _domain(url.rstrip(".,;:!?"))
    return any(d == a or d.endswith("." + a) for a in ALLOWED_DOMAINS)


def guard_output(text: str) -> dict:
    """Returns the cleaned text and what was changed (no raw values are returned)."""
    changes = {"emails": 0, "cards": 0, "phones": 0, "links_removed": 0}

    def drop_link(m):
        if _allowed(m.group(0)):
            return m.group(0)
        changes["links_removed"] += 1
        return "[link removed]"

    out = URL.sub(drop_link, text)
    out, changes["emails"] = EMAIL.subn("[email masked]", out)
    out, changes["cards"] = CARD.subn("[card number masked]", out)
    out, changes["phones"] = PHONE.subn("[phone masked]", out)
    return {"text": out, "changes": changes, "modified": any(changes.values())}
