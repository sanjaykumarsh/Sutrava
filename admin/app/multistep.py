"""Multi-step questions (change 0006).

Some questions need several look-ups: "Compare the decisions of the April and June meetings", "Who chairs
the committee that approved the budget?". One search for the whole question often finds only one side.

Here a question that looks like it needs more than one look-up is split by the rewrite model into at most
MAX_SUB sub-questions; each is searched on its own (same permissions, privacy and reranking), and the
results are merged so every sub-question keeps its best passages. Simple questions skip all of this, so
they cost no extra model call.
"""
from __future__ import annotations

import json
import logging
import re

from . import llm, search

log = logging.getLogger(__name__)

MAX_SUB = 4
KEEP_PER_SUB = 2
KEEP_WHOLE = 4        # the whole question's own best passages always come first (see search_all)

# Cheap signals that a question may need more than one look-up; only then is the model asked to plan.
_SIGNALS = re.compile(
    r"\b(compare|comparison|difference|differ|versus|vs\.?|both|each of|between .+ and|changed? (from|between)"
    r"|before and after|and (also|then)|as well as)\b"
    r"|\b(who|which|what)\b[^?]*\b(that|which|who)\b[^?]*\b(approved|chairs?|leads?|manages?|organi[sz]ed|signed|decided)\b",
    re.I)
_MONTHS = re.compile(r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sep(tember)?|oct(ober)?"
                     r"|nov(ember)?|dec(ember)?|20\d\d)\b", re.I)

PLAN_PROMPT = (
    "Split the question into the separate look-ups needed to answer it from documents. Reply with JSON only: "
    '{"sub_questions": ["...", "..."]}. Use 2 to 4 short, self-contained questions, keeping names, dates and '
    'places from the original. If one look-up is enough, reply {"sub_questions": []}.\n\nQuestion: ')


def needs_plan(question: str) -> bool:
    q = question or ""
    return bool(_SIGNALS.search(q)) or len({m.group(0).lower()[:3] for m in _MONTHS.finditer(q)}) >= 2


def parse_plan(text: str, question: str) -> list[str]:
    """Sub-questions from the model's reply; [] when it says one look-up is enough or the reply is unusable."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        subs = json.loads(m.group(0)).get("sub_questions") if m else None
    except (ValueError, AttributeError):
        return []
    if not isinstance(subs, list):
        return []
    seen, out = set(), []
    for s in subs:
        s = str(s).strip()[:300]
        if s and s.lower() not in seen and s.lower() != question.strip().lower():
            seen.add(s.lower())
            out.append(s)
    return out[:MAX_SUB] if len(out) >= 2 else []


def plan(question: str, chain) -> list[str]:
    """Ask the rewrite model for sub-questions, only when the question looks multi-part."""
    if not needs_plan(question):
        return []
    try:
        out = llm.complete(chain, "You plan document searches. Reply with JSON only.",
                           [{"role": "user", "content": PLAN_PROMPT + question}],
                           temperature=0, max_tokens=300, timeout=15)
    except llm.LLMError as exc:
        log.warning("planning failed, searching the question as asked: %s", exc)
        return []
    return parse_plan(out["text"], question)


def merge(per_sub: list[list[dict]], k: int, keep_first: int = KEEP_PER_SUB) -> list[dict]:
    """The first list keeps its best keep_first passages, every other list its best KEEP_PER_SUB; then the
    rest, round-robin, up to k (and at least what was kept, so a 4-part question isn't squeezed into 8 slots)."""
    limit = max(k, keep_first + KEEP_PER_SUB * (len(per_sub) - 1))
    seen, merged = set(), []

    def take(r, sub_index):
        if r["chunk_id"] not in seen and len(merged) < limit:
            seen.add(r["chunk_id"])
            merged.append({**r, "sub_question": sub_index})

    for i, rs in enumerate(per_sub):
        for r in [r for r in rs if r["chunk_id"] not in seen][:keep_first if i == 0 else KEEP_PER_SUB]:
            take(r, i)
    depth = max((len(rs) for rs in per_sub), default=0)
    for pos in range(depth):
        for i, rs in enumerate(per_sub):
            if pos < len(rs):
                take(rs[pos], i)
    return merged


def search_all(kb_id, question: str, sub_questions: list[str], k: int, force_fallback: bool = False) -> dict:
    """Search the whole question and every sub-question, and merge; the result looks like search.search()'s.
    The whole question's best KEEP_WHOLE passages come first, so splitting never loses what one search finds
    (on the eval set, a split question once missed the confidential source a single search had ranked first)."""
    founds = [search.search(kb_id, q, k=k, force_fallback=force_fallback) for q in [question, *sub_questions]]
    first = founds[0]
    notes = [f"Split into {len(sub_questions)} look-ups: " + "; ".join(sub_questions) + "."]
    for f in founds:
        notes += [n for n in f["notes"] if n not in notes]
    return {**first, "results": merge([f["results"] for f in founds], k, keep_first=KEEP_WHOLE), "notes": notes,
            "sub_questions": sub_questions,
            # each sub-question's own ranking, for privacy routing (change 0038: answer.sub_question_first)
            "parts": [f["results"] for f in founds[1:]],
            "synonyms": sorted({s for f in founds for s in (f.get("synonyms") or [])}),
            "models_used": sorted({m for f in founds for m in f["models_used"]}),
            "candidates": sum(f["candidates"] for f in founds), "ms": sum(f["ms"] for f in founds)}
