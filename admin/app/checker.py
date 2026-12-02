"""Answer checking (change 0009): is each sentence of an answer supported by its sources?

After an answer has streamed, its claim sentences are paired with the passages they cite (or, uncited, the
top passages given to the model) and scored by a local natural-language-inference model in the guard service.
Nothing leaves the machine, so confidential answers are checked the same way. If the guard is down or still
loading, the answer is simply left unchecked.
"""
from __future__ import annotations

import logging
import re

from . import guard, search
from .utility import env_flag

log = logging.getLogger(__name__)

ENABLED = env_flag("ANSWER_CHECK_ENABLED")
# Entailment thresholds, calibrated on the eval set (2026-11-11): against an unrelated answer's sources the
# best window scores about 0.2 and reaches 0.4 for only 3% of sentences, 0.3 for 17%.
SUPPORTED, PARTLY = 0.4, 0.3
MAX_SENTENCES = 20
PASSAGE_CHARS = 4000                  # how much of each passage is checked
WINDOW_CHARS = 400                    # passages are judged in short windows: NLI scores long premises too low
_CITE = re.compile(r"\[(\d{1,2})\]")


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_TABLE_RULE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def claims(answer: str) -> list[tuple[str, str]]:
    """(shown, judged) for each claim of an answer: Markdown bullets and sentences, without headings, bare labels
    and the 'couldn't find' refusal, which make no claim to check. Change 0038: a Markdown table's header and
    rule lines are no claims, and each row is judged as 'Header: value; ...'."""
    out: list[tuple[str, str]] = []
    lines = (answer or "").splitlines()
    header: list[str] | None = None
    for i, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith("|"):                       # a Markdown table
            if _TABLE_RULE.match(stripped):
                continue
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if header is None and _TABLE_RULE.match(nxt):
                header = _cells(stripped)                   # the header row names the columns, it claims nothing
                continue
            cells = _cells(stripped)
            names = header or [""] * len(cells)
            judged = "; ".join(f"{h}: {v}" if h else v for h, v in zip(names, cells) if v)
            shown = " | ".join(c for c in cells if c)
            if len(re.findall(r"\w+", _CITE.sub("", judged))) >= 3:
                out.append((shown, judged))
            continue
        header = None
        line = _BULLET.sub("", raw).strip()
        if not line or line.startswith("#"):
            continue
        # A listed item is judged on its own. Measured on the eval set (change 0038), adding its lead-in line
        # ("The committee is responsible for:") lowered the checker's scores (support 0.80 -> 0.73): the
        # longer claim is harder to find in a passage window.
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", line):
            s = s.strip()
            words = re.findall(r"\w+", _CITE.sub("", s))
            if len(words) < 4 or s.endswith(":") or re.search(r"couldn.t find|don.t (contain|cover|mention)", s, re.I):
                continue
            out.append((s, s))
    return out[:MAX_SENTENCES]


def sentences(answer: str) -> list[str]:
    """Claim sentences of an answer, as shown to the reader."""
    return [shown for shown, _ in claims(answer)]


# change 0029: wording that makes no claim and date formats lowered the model's scores for correct sentences
_OPENER = re.compile(r"^(?:(?:based on|according to|from) (?:the )?(?:provided |given |available )?"
                     r"(?:sources|documents|passages|information|context)\s*,\s*"
                     r"|the (?:provided |given )?(?:sources|documents|passages) (?:say|state|show|indicate)s? that\s+)",
                     re.I)
_MONTHS = {"jan": "January", "feb": "February", "mar": "March", "apr": "April", "jun": "June", "jul": "July",
           "aug": "August", "sep": "September", "sept": "September", "oct": "October", "nov": "November",
           "dec": "December"}
_FULL = "January|February|March|April|May|June|July|August|September|October|November|December"
_ABBR = "|".join(sorted(_MONTHS, key=len, reverse=True))


def claim(sentence: str) -> str:
    """What a sentence claims: without citation numbers and without a claim-free opener at its start."""
    s = _CITE.sub("", sentence)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s).strip()
    stripped = _OPENER.sub("", s, count=1)
    if stripped != s and stripped:
        stripped = stripped[0].upper() + stripped[1:]
    return stripped


def normalise(text: str) -> str:
    """Dates written one way: full month names, no leading zero on the day, and 'to' for a dash between dates."""
    t = re.sub(rf"\b({_ABBR})\.?(?=\s+\d)", lambda m: _MONTHS[m.group(1).lower()], text or "", flags=re.I)
    t = re.sub(rf"(?<=\d\s)({_ABBR})\.?\b", lambda m: _MONTHS[m.group(1).lower()], t, flags=re.I)
    t = re.sub(rf"\b({_FULL})\s+0(\d)\b", r"\1 \2", t)
    t = re.sub(rf"\b0(\d)\s+({_FULL})\b", r"\1 \2", t)
    t = re.sub(rf"(\d{{4}})\s*[-–—]+\s*(?=(?:{_FULL})\b|\d{{1,2}}\s+(?:{_FULL})\b)", r"\1 to ", t)
    return t


def windows(passage: str) -> list[str]:
    """A passage cut at sentence and line ends into windows of about WINDOW_CHARS, plus each pair of
    neighbouring windows, so a claim drawn from two adjacent sentences can still be matched."""
    parts = [p for p in re.split(r"(?<=[.!?])\s+|\n+", passage or "") if p.strip()]
    out, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) > WINDOW_CHARS:
            out.append(cur)
            cur = ""
        cur = f"{cur} {p}".strip()
    if cur:
        out.append(cur)
    return out + [f"{out[i]} {out[i + 1]}" for i in range(len(out) - 1)]


def pairs_for(sentence: str, sources: list[dict], uncited_all: bool = False) -> list[str]:
    """The premises a sentence is judged against: windows of the passages it cites, else of the first three
    (answers: the top-ranked passages) or of all of them (wiki pages, change 0022: their sources aren't ranked)."""
    cited = [int(n) for n in _CITE.findall(sentence) if 0 < int(n) <= len(sources)]
    picked = [sources[n - 1] for n in dict.fromkeys(cited)] or (sources if uncited_all else sources[:3])
    # a section expanded from a matched child is read around that child (change 0038)
    return [w for s in picked for w in windows(search.passage_window(s, PASSAGE_CHARS))]


def verdict(entailment: float) -> str:
    return "supported" if entailment >= SUPPORTED else "partly" if entailment >= PARTLY else "unsupported"


def check(answer: str, sources: list[dict], timeout: float = 20, uncited_all: bool = False) -> dict | None:
    """{'support': share supported (partly counts half), 'checked': n, 'sentences': [{text, status, score}]},
    or None when there's nothing to check or the checker isn't available."""
    if not ENABLED or not sources:
        return None
    found = claims(answer)
    if not found:
        return None
    jobs, owner = [], []
    for i, (s, judged) in enumerate(found):
        hypothesis = normalise(claim(judged))
        for passage in pairs_for(s, sources, uncited_all):
            jobs.append({"premise": normalise(passage), "hypothesis": hypothesis})
            owner.append(i)
    try:
        scores = guard.nli_scores(jobs, timeout=timeout)
    except guard.GuardUnavailable as exc:
        log.info("answer left unchecked: %s", exc)
        return None
    best = [0.0] * len(found)
    for i, sc in zip(owner, scores):
        best[i] = max(best[i], sc.get("entailment", 0.0))
    rows = [{"text": s, "status": verdict(b), "score": round(b, 3)} for (s, _), b in zip(found, best)]
    support = sum(1 if r["status"] == "supported" else 0.5 if r["status"] == "partly" else 0 for r in rows) / len(rows)
    return {"support": round(support, 3), "checked": len(rows), "sentences": rows,
            "unsupported": [r["text"] for r in rows if r["status"] == "unsupported"]}
