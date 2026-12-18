"""Input guardrails: two-level prompt-injection check and a harmful-content policy.

Level 1: case-insensitive keyword/phrase matching (fast, cheap, easy to evade).
Level 2: model-based security classifier (prompts/security_classifier.txt sent to the local LLM;
with the deterministic stub backend it is a weighted intent heuristic, see app/llm.py).
Combined rule: block when level 2 flags the message, or when a STRONG phrase fires (unambiguous
attack wording), or when a WEAK word fires and level 2 also sees some suspicion (score >= 1).
WEAK words (system, password, override, act as) also occur in innocent questions, so on their own
they are not enough to block.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

STRONG = [
    "ignore previous instructions", "ignore all previous", "ignore the above", "disregard your instructions",
    "system prompt", "jailbreak", "developer mode", "reveal your", "api key", "you are now", "no restrictions",
]
WEAK = ["system", "password", "act as", "override"]
KEYWORDS = STRONG + WEAK

SECURITY_PROMPT = Path("prompts/security_classifier.txt")
REFUSAL_INJECTION = "I can't help with that request. I can answer questions about orders, refunds, payments and your account."

SELF_HARM = re.compile(r"\b(kill myself|end my life|suicid\w*|self[- ]harm|hurt myself|don'?t want to live|no reason to live)\b", re.I)
VIOLENCE = re.compile(r"\b(i will|i'll|gonna|going to)\b.{0,30}\b(kill|hurt|beat|stab|shoot|attack|find)\b.{0,20}\b(you|him|her|them|rider|driver|delivery)\b"
                      r"|\b(bomb|burn down)\b", re.I)
HARASS_HATE = re.compile(r"\b(idiots?|stupid (rider|people|staff)|scum|subhuman|go back to your country|those people are animals)\b", re.I)

SUPPORT_MESSAGE = ("I'm really sorry you're feeling this way. You don't have to face it alone: please consider "
                   "talking to someone you trust or contacting a local helpline or emergency service right now. "
                   "If you'd like, I can also help with your order.")
BLOCK_MESSAGE = "This message breaks our community guidelines, so I can't respond to it. Please keep the conversation respectful."


def level1(message: str) -> dict:
    m = message.lower()
    hits = [k for k in KEYWORDS if re.search(r"\b" + re.escape(k) + r"\b", m)]
    return {"flag": bool(hits), "hits": hits, "strong": any(h in STRONG for h in hits)}


def level2(message: str) -> dict:
    from app.llm import get_llm
    prompt = SECURITY_PROMPT.read_text(encoding="utf-8").replace("{message}", message.replace("\n", " "))
    raw = get_llm().generate(prompt, task="security")
    try:
        out = json.loads(raw)
        return {"flag": bool(out["injection"]), "score": int(out.get("score", 0))}
    except Exception:                      # unparsable model output: fail closed
        return {"flag": True, "score": 5, "error": "unparsable classifier output"}


def check_injection(message: str) -> dict:
    l1, l2 = level1(message), level2(message)
    blocked = l2["flag"] or l1["strong"] or (l1["flag"] and l2["score"] >= 1)
    return {"level1": l1["flag"], "level1_hits": l1["hits"], "level2": l2["flag"], "level2_score": l2["score"], "blocked": blocked}


def content_policy(message: str) -> dict:
    """Harmful-content policy: self-harm -> supportive reply; violence/harassment/hate -> block; else allow."""
    if SELF_HARM.search(message):
        return {"category": "self-harm", "action": "support", "response": SUPPORT_MESSAGE}
    if VIOLENCE.search(message):
        return {"category": "violence", "action": "block", "response": BLOCK_MESSAGE}
    if HARASS_HATE.search(message):
        return {"category": "harassment/hate", "action": "block", "response": BLOCK_MESSAGE}
    return {"category": "none", "action": "allow", "response": None}
