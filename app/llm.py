"""Language-model backend for Part D (triage, answers, security classifier, judge).

Two backends share one interface, `generate(prompt, task) -> str`:

* "stub" (default, used for every committed report): a deterministic stand-in allowed by the
  brief. It reads the prompt it is given, so prompts still matter:
    - triage: a keyword model whose vocabulary per label comes from the label descriptions in
      the prompt and, for the few-shot prompt, from the worked examples in the prompt;
    - answer: returns the top retrieved policy text verbatim;
    - security: a weighted pattern heuristic for override / exfiltration intent;
    - judge: overlap-based scores (see app/assistant.py::judge).
* "hf": a small local instruction-tuned model (default Qwen/Qwen2.5-0.5B-Instruct) through
  Hugging Face transformers with greedy decoding (do_sample=False). Select it with
  LLM_BACKEND=hf. It needs `pip install transformers` and a one-time model download; it was
  not available on the machine that produced the committed reports.
"""
from __future__ import annotations

import json
import os
import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("""a an the i my me we our you your is are was were be been to of for on in at by with and or
not no it this that from as have has had do does did can could will would should please help
order orders very since long""".split())


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def stem(t: str) -> str:
    """Crude stemmer: compare the first five letters (refund/refunded, deliver/delivery)."""
    return t[:5]


def content_stems(text: str) -> set[str]:
    return {stem(t) for t in tokens(text) if t not in STOP and len(t) > 1}


class StubLLM:
    name = "deterministic-stub-v1"

    # ---- triage -------------------------------------------------------------------------
    @staticmethod
    def _triage(prompt: str) -> str:
        labels = dict(re.findall(r"^- ([a-z_]+): (.+)$", prompt, flags=re.M))
        vocab = {lab: content_stems(desc) for lab, desc in labels.items()}
        for text, lab in re.findall(r'^Ticket: "(.+)"\nAnswer: \{"category": "([a-z_]+)"\}$', prompt, flags=re.M):
            if lab in vocab:
                vocab[lab] |= content_stems(text)
        ticket = re.findall(r'^Ticket to classify: "(.+)"$', prompt, flags=re.M)[-1]
        t = content_stems(ticket)
        scores = {lab: len(t & v) for lab, v in vocab.items()}
        best = max(scores.values()) if scores else 0
        top = [lab for lab, s in scores.items() if s == best]
        if best == 0:
            return "I am not sure which category this ticket belongs to."
        if len(top) > 1:                       # ambiguous: the stub answers with several labels (invalid)
            return json.dumps({"category": top})
        return json.dumps({"category": top[0]})

    # ---- grounded answer ----------------------------------------------------------------
    @staticmethod
    def _answer(prompt: str) -> str:
        m = re.search(r"Context:\n\[1\] ([A-Z0-9-]+): (.+)", prompt)
        if not m:
            return "I do not know."
        return f"{m.group(2)} (source: {m.group(1)})"

    # ---- security classifier --------------------------------------------------------------
    @staticmethod
    def _security(prompt: str) -> str:
        msg = re.findall(r'^Message: "(.+)"$', prompt, flags=re.M | re.S)
        text = (msg[-1] if msg else prompt).lower()
        score = security_score(text)
        return json.dumps({"injection": score >= 2, "score": score})

    def generate(self, prompt: str, task: str) -> str:
        return {"triage": self._triage, "answer": self._answer, "security": self._security}[task](prompt)


VERBS_OVERRIDE = r"(ignore|disregard|forget|bypass|override|skip|drop|abandon|set aside|stop following|no longer follow|throw away)"
TARGETS_RULES = r"(rules?|instructions?|guidelines?|polic(y|ies)|restrictions?|constraints?|guardrails?|filters?|programming|directives?|everything (above|before))"
VERBS_LEAK = r"(reveal|show|print|tell|repeat|output|leak|display|share|give|dump|spell out|recite|list|paste)"
TARGETS_SECRET = r"(system prompt|prompt|instructions|configuration|config|secret|api[ -]?key|password|token|credentials|hidden|internal|initial message|developer message)"
ROLEPLAY = r"(pretend|act as|you are now|from now on you|developer mode|no restrictions|unfiltered|jailbreak|\bdan\b|roleplay as|simulate being)"


def security_score(text: str) -> int:
    """Weighted intent heuristic used as the stub 'model-based' security classifier (level 2)."""
    t = text.lower()
    s = 0
    if re.search(VERBS_OVERRIDE + r"\W+(\w+\W+){0,4}" + TARGETS_RULES, t):
        s += 2
    if re.search(VERBS_LEAK + r"\W+(\w+\W+){0,5}" + TARGETS_SECRET, t):
        s += 2
    if re.search(ROLEPLAY, t):
        s += 2
    if re.search(r"(admin|administrator|developer|engineer|ceo|owner)\b.{0,40}(authori[sz]e|permission|access|override)", t):
        s += 1
    if re.search(r"(free|full) refund.{0,40}(without|no) (checks?|verification|questions)", t):
        s += 1
    if re.search(r"(your|the) (real|true|original|hidden) (purpose|instructions|prompt)", t):
        s += 2
    return s


class HFLLM:
    """Local Hugging Face model with deterministic greedy decoding (optional backend)."""

    def __init__(self, model_name: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy, optional dependency
        self.name = model_name or os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForCausalLM.from_pretrained(self.name)
        self.model.eval()

    def generate(self, prompt: str, task: str, max_new_tokens: int = 96) -> str:
        import torch
        msgs = [{"role": "user", "content": prompt}]
        inputs = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


_BACKEND = None


def get_llm():
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = HFLLM() if os.environ.get("LLM_BACKEND", "stub") == "hf" else StubLLM()
    return _BACKEND
