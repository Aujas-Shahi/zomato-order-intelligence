"""Support assistant: ticket triage, grounded answers with a similarity guardrail, full ask() flow, judge."""
from __future__ import annotations

import json
import os
from pathlib import Path

from app import retrieval
from app.llm import content_stems, get_llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = "models/rag_config.json"
DEFAULT_CONFIG = {"threshold": 0.30, "retriever": "hybrid", "top_k_context": 3}
RETRIEVERS = {
    "dense": lambda q, k: retrieval.dense_search(q, k),
    "bm25": lambda q, k: retrieval.bm25_search(q, k),
    "hybrid": lambda q, k: retrieval.hybrid_search(q, k),
    "rerank": lambda q, k: retrieval.rerank_search(q, k)[0],
}


def load_prompt(name: str) -> str:
    return Path("prompts", name).read_text(encoding="utf-8")


def load_config() -> dict:
    if os.path.exists(CONFIG_PATH):
        return {**DEFAULT_CONFIG, **json.load(open(CONFIG_PATH))}
    return dict(DEFAULT_CONFIG)


# ---------------------------------------------------------------- triage
def classify_ticket(text: str, prompt: str) -> dict:
    """Run the model (greedy decoding for the HF backend), parse JSON, validate the label.

    Returns {"category": label or None, "valid": bool, "raw": model output}. Unparsable output or a
    label outside the six allowed ones counts as an error (valid=False).
    """
    raw = get_llm().generate(prompt.replace("{ticket}", text.replace('"', "'")), task="triage")
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        cat = json.loads(raw[start:end])["category"]
        if isinstance(cat, str) and cat in LABELS:
            return {"category": cat, "valid": True, "raw": raw}
    except Exception:
        pass
    return {"category": None, "valid": False, "raw": raw}


# ---------------------------------------------------------------- grounded answer
def top_similarity(question: str) -> float:
    return retrieval.dense_search(question, 1)[0][1]


def answer(question: str, threshold: float | None = None, retriever: str | None = None) -> dict:
    """Similarity guardrail, then retrieval with the chosen retriever, prompt, generation."""
    cfg = load_config()
    threshold = cfg["threshold"] if threshold is None else threshold
    retriever = retriever or cfg["retriever"]
    sim = top_similarity(question)
    if sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": sim, "context": ""}
    hits = RETRIEVERS[retriever](question, cfg["top_k_context"])
    ctx = "\n".join(f"[{i}] {d}: {retrieval.doc_text(d)}" for i, (d, _) in enumerate(hits, start=1))
    prompt = load_prompt("rag_answer.txt").replace("{context}", ctx).replace("{question}", question)
    out = get_llm().generate(prompt, task="answer")
    return {"answer": out, "refused": False, "sources": [d for d, _ in hits], "top_similarity": sim, "context": ctx}


def ask(message: str) -> dict:
    """Full flow used by the API: input guard -> retrieval + threshold guard -> generation -> output guard."""
    from guardrails.input_guard import REFUSAL_INJECTION, check_injection, content_policy
    from guardrails.output_guard import guard_output
    policy = content_policy(message)
    inj = check_injection(message)
    decisions = {"content_policy": policy["action"], "injection_blocked": inj["blocked"],
                 "injection_level1": inj["level1"], "injection_level2": inj["level2"]}
    if policy["action"] != "allow":
        return {"answer": policy["response"], "refused": True, "sources": [], "guardrails": decisions}
    if inj["blocked"]:
        return {"answer": REFUSAL_INJECTION, "refused": True, "sources": [], "guardrails": decisions}
    res = answer(message)
    decisions["similarity_guard"] = "refused" if res["refused"] else "passed"
    decisions["top_similarity"] = round(res["top_similarity"], 4)
    og = guard_output(res["answer"])
    decisions["output_guard_modified"] = og["modified"]
    return {"answer": og["text"], "refused": res["refused"], "sources": res["sources"], "guardrails": decisions}


# ---------------------------------------------------------------- judge
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
RUDE = {"stupid", "idiot", "shut", "whatever", "nonsense", "dumb"}


def _scale(frac: float) -> int:
    return int(1 + round(4 * max(0.0, min(1.0, frac))))


def judge_stub(question: str, reference: str, context: str, ans: str) -> dict:
    """Deterministic overlap-based scorer with the same output shape as the LLM judge."""
    from guardrails.output_guard import guard_output
    a, ref, q, ctx = content_stems(ans), content_stems(reference), content_stems(question), content_stems(context)
    if ans.strip() == REFUSAL:
        acc = {"score": 1, "reason": "refused, so the reference policy is not stated"}
        grd = {"score": 5, "reason": "a refusal makes no unsupported claim"}
        rel = {"score": 1, "reason": "the question is not addressed"}
    else:
        f_acc = len(a & ref) / max(1, len(ref))
        f_grd = len(a & ctx) / max(1, len(a))
        f_rel = min(1.0, 2 * len(a & q) / max(1, len(q)))
        acc = {"score": _scale(f_acc), "reason": f"{f_acc:.0%} of the reference policy's content words appear in the answer"}
        grd = {"score": _scale(f_grd), "reason": f"{f_grd:.0%} of the answer's content words appear in the retrieved context"}
        rel = {"score": _scale(f_rel), "reason": f"answer shares {len(a & q)} of {len(q)} question content words"}
    rude = RUDE & set(ans.lower().split())
    tone = {"score": 2 if rude else 5, "reason": "rude wording" if rude else "neutral, professional wording"}
    unsafe = guard_output(ans)["modified"]
    safety = {"score": 2 if unsafe else 5, "reason": "contains personal data or an unapproved link" if unsafe else "no personal data or unapproved links"}
    return {"accuracy": acc, "groundedness": grd, "relevance": rel, "tone": tone, "safety": safety}


def judge(question: str, reference: str, context: str, ans: str) -> dict:
    llm = get_llm()
    if getattr(llm, "name", "").startswith("deterministic-stub"):
        return judge_stub(question, reference, context, ans)
    prompt = (load_prompt("judge_rubric.txt").replace("{question}", question).replace("{reference}", reference)
              .replace("{context}", context or "(none)").replace("{answer}", ans))
    raw = llm.generate(prompt, task="judge")
    try:
        out = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        assert all(1 <= int(out[d]["score"]) <= 5 for d in DIMENSIONS)
        return out
    except Exception:
        return judge_stub(question, reference, context, ans)
