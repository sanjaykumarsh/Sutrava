"""Chunking strategies.

Pure Python with no external dependencies, so the admin console's preview shows
exactly what the ingestion worker will produce (the worker imports this module).

Token counts are estimated as ceil(characters / 4), which is close to most LLM
tokenizers for English. Swap ``estimate_tokens`` for a real tokenizer if needed.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- catalog

METHODS: dict[str, str] = {
    "auto": "Inspects each document's content and picks the best method below, recording why",
    "structure":"Headings and sections first, tables kept whole, paragraphs packed to the size limit",
    "fixed": "Equal-size windows with overlap, ignoring structure",
    "recursive": "Paragraphs, then lines, then sentences, then words until pieces fit",
    "sentence": "Groups of whole sentences",
    "markdown": "One chunk per Markdown section",
    "page": "One chunk per page (form-feed separated)",
    "semantic": "New chunk where the topic changes between sentences",
    "parent_child": "Small child chunks for search, linked to large parent sections",
    "code": "Function and class boundaries",
    "qa": "One chunk per question and answer",
    "table": "CSV / table rows in groups, header repeated",
}

DEFAULT_PARAMS: dict[str, dict] = {
    # Thresholds for automatic selection. "overrides" sets parameters for the method it picks,
    # e.g. {"table": {"rows_per_chunk": 50}}; methods not listed use their defaults.
    "auto": {"table_ratio": 0.8, "code_ratio": 0.5, "qa_min_pairs": 3, "qa_ratio": 0.3,
             "short_doc_tokens": 500, "long_prose_tokens": 3000, "short_page_tokens": 200,
             "min_headings": 2, "overrides": {}},
    "structure": {"max_tokens": 600, "min_tokens": 80, "overlap_tokens": 60,
                  "keep_tables_whole": True, "add_context_prefix": True},
    "fixed": {"max_tokens": 512, "overlap_tokens": 64},
    "recursive": {"max_tokens": 800, "overlap_tokens": 100, "separators": ["\n\n", "\n", ". ", " "]},
    "sentence": {"sentences_per_chunk": 5, "overlap_sentences": 1, "max_tokens": 400},
    "markdown": {"heading_levels": [1, 2, 3], "max_tokens": 1000, "overlap_tokens": 50},
    "page": {"max_tokens": 1500},
    "semantic": {"max_tokens": 800, "min_tokens": 100, "breakpoint_percentile": 85},
    "parent_child": {"parent_max_tokens": 1500, "child_max_tokens": 300, "child_overlap_tokens": 40},
    "code": {"max_tokens": 1200, "overlap_tokens": 0},
    "qa": {"question_pattern": r"^(Q:|Question:|\d+\.|#+ ).*\?\s*$", "max_tokens": 600},
    "table": {"rows_per_chunk": 25, "max_tokens": 1000},
}

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    index: int
    content: str
    token_count: int
    chunk_type: str = "text"
    level: int = 0                     # 0 = leaf, 1 = parent section
    parent_index: int | None = None
    section_path: list[str] = field(default_factory=list)
    page: int | None = None            # first page (PDFs and slides: text has form feeds between pages)
    context_prefix: str | None = None
    page_end: int | None = None        # last page, when the chunk spans a page break


@dataclass
class ChunkResult:
    method: str
    params: dict
    chunks: list[Chunk]
    warnings: list[str]
    decision: dict | None = None      # set when the "auto" strategy chose the method

    @property
    def stats(self) -> dict:
        leaves = [c for c in self.chunks if c.level == 0]
        sizes = [c.token_count for c in leaves] or [0]
        limit = self.params.get("child_max_tokens") or self.params.get("max_tokens")
        return {
            "chunks": len(leaves),
            "parents": len(self.chunks) - len(leaves),
            "total_tokens": sum(sizes),
            "min_tokens": min(sizes),
            "avg_tokens": round(sum(sizes) / max(len(leaves), 1)),
            "max_tokens": max(sizes),
            "over_limit": sum(1 for s in sizes if limit and s > limit),
            "limit": limit,
        }


# --------------------------------------------------------------------------- helpers

def estimate_tokens(text: str) -> int:
    text = text.strip()
    return 0 if not text else max(1, math.ceil(len(text) / 4))


def readable_title(title: str | None) -> str | None:
    """'Governor_Roster_-03-14-2024.xls' -> 'Governor Roster 03 14 2024' (better for embeddings and keywords)."""
    if not title:
        return title
    stem = re.sub(r"\.(pdf|docx?|xlsx?|pptx?|csv|tsv|txt|md|markdown|png|jpe?g|html?)$", "", title.strip(), flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", stem)).strip() or title


def params_hash(method: str, params: dict) -> str:
    """Fingerprint of a strategy's settings, stored on each chunk to detect stale chunks."""
    blob = json.dumps({"method": method, "params": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def merged_params(method: str, params: dict | None) -> dict:
    return {**DEFAULT_PARAMS.get(method, {}), **(params or {})}


def validate_params(method: str, params: dict) -> list[str]:
    if method not in DEFAULT_PARAMS:
        return [f"Unknown method '{method}'"]
    if not isinstance(params, dict):
        return ["Parameters must be a JSON object"]
    if method == "auto":
        return _validate_auto(merged_params(method, params))
    p = merged_params(method, params)
    errors: list[str] = []

    int_keys = ["max_tokens", "min_tokens", "overlap_tokens", "parent_max_tokens", "child_max_tokens",
                "child_overlap_tokens", "sentences_per_chunk", "overlap_sentences", "rows_per_chunk",
                "breakpoint_percentile"]
    for k in int_keys:
        if k in p and (not isinstance(p[k], int) or isinstance(p[k], bool) or p[k] < 0):
            errors.append(f"{k} must be a whole number of 0 or more")
    if errors:
        return errors

    for k in ["max_tokens", "parent_max_tokens", "child_max_tokens", "sentences_per_chunk", "rows_per_chunk"]:
        if k in p and p[k] < 1:
            errors.append(f"{k} must be at least 1")
    if p.get("max_tokens", 0) > 8000:
        errors.append("max_tokens above 8000 is larger than most embedding models accept")
    if "overlap_tokens" in p and "max_tokens" in p and p["overlap_tokens"] >= p["max_tokens"]:
        errors.append("overlap_tokens must be smaller than max_tokens")
    if "min_tokens" in p and "max_tokens" in p and p["min_tokens"] > p["max_tokens"]:
        errors.append("min_tokens cannot be larger than max_tokens")
    if method == "parent_child":
        if p["child_max_tokens"] >= p["parent_max_tokens"]:
            errors.append("child_max_tokens must be smaller than parent_max_tokens")
        if p["child_overlap_tokens"] >= p["child_max_tokens"]:
            errors.append("child_overlap_tokens must be smaller than child_max_tokens")
    if method == "sentence" and p["overlap_sentences"] >= p["sentences_per_chunk"]:
        errors.append("overlap_sentences must be smaller than sentences_per_chunk")
    if method == "semantic" and not 1 <= p["breakpoint_percentile"] <= 99:
        errors.append("breakpoint_percentile must be between 1 and 99")
    if method == "recursive":
        seps = p.get("separators")
        if not isinstance(seps, list) or not seps or not all(isinstance(s, str) and s for s in seps):
            errors.append("separators must be a non-empty list of non-empty strings")
    if method == "markdown":
        levels = p.get("heading_levels")
        if not isinstance(levels, list) or not levels or not all(isinstance(x, int) and 1 <= x <= 6 for x in levels):
            errors.append("heading_levels must be a list of numbers from 1 to 6")
    if method == "qa":
        try:
            re.compile(p.get("question_pattern", ""))
        except re.error as exc:
            errors.append(f"question_pattern is not a valid regular expression: {exc}")
    return errors


def _validate_auto(p: dict) -> list[str]:
    errors: list[str] = []
    for k in ("table_ratio", "code_ratio", "qa_ratio"):
        v = p.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1:
            errors.append(f"{k} must be a number above 0 and at most 1")
    for k in ("qa_min_pairs", "short_doc_tokens", "long_prose_tokens", "short_page_tokens", "min_headings"):
        v = p.get(k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            errors.append(f"{k} must be a whole number of at least 1")
    overrides = p.get("overrides")
    if not isinstance(overrides, dict):
        errors.append("overrides must be a JSON object, like {\"table\": {\"rows_per_chunk\": 50}}")
    else:
        for m, sub in overrides.items():
            if m == "auto" or m not in DEFAULT_PARAMS:
                errors.append(f"overrides: '{m}' is not a method automatic selection can choose")
            else:
                errors.extend(f"overrides.{m}: {e}" for e in validate_params(m, sub))
    return errors


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PARA_RE = re.compile(r"\n\s*\n")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in _PARA_RE.split(text):
        out.extend(s.strip() for s in _SENT_RE.split(para.strip()) if s.strip())
    return out


def tail_overlap(text: str, overlap_tokens: int) -> str:
    """Last ~overlap_tokens of text, starting at a word boundary."""
    chars = overlap_tokens * 4 - 1
    if chars <= 0 or not text:
        return ""
    tail = text[-chars:]
    if len(text) > chars:
        cut = tail.find(" ")
        if 0 <= cut < len(tail) - 1:
            tail = tail[cut + 1:]
    return tail.strip()


def hard_split(text: str, max_tokens: int) -> list[str]:
    """Split on whitespace into pieces of at most max_tokens; slice words longer than that."""
    max_chars = max_tokens * 4
    out: list[str] = []
    cur = ""
    for word in text.split():
        while len(word) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{cur} {word}" if cur else word
        if len(candidate) > max_chars:
            out.append(cur)
            cur = word
        else:
            cur = candidate
    if cur:
        out.append(cur)
    return out


def recursive_split(text: str, max_tokens: int, separators: list[str] | None = None,
                    joiner: str = "\n\n") -> list[tuple[str, str]]:
    """Split text into pieces that each fit max_tokens.

    Returns (piece, joiner) pairs, where joiner is the separator that should precede
    the piece when pieces are packed back together.
    """
    separators = DEFAULT_SEPARATORS if separators is None else separators
    text = text.strip()
    if not text:
        return []
    if estimate_tokens(text) <= max_tokens:
        return [(text, joiner)]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = [p for p in text.split(sep) if p.strip()]
        if len(parts) < 2:
            continue
        rejoin = " " if sep.strip() and sep.endswith(" ") else sep
        out: list[tuple[str, str]] = []
        for j, part in enumerate(parts):
            if sep.startswith(".") and j < len(parts) - 1 and not part.rstrip().endswith("."):
                part = part.rstrip() + "."
            out.extend(recursive_split(part, max_tokens, separators[i + 1:], joiner if j == 0 else rejoin))
        return out
    pieces = hard_split(text, max_tokens)
    return [(p, joiner if k == 0 else " ") for k, p in enumerate(pieces)]


def pack(pairs: list[tuple[str, str]], max_tokens: int, overlap_tokens: int = 0) -> list[str]:
    """Greedily merge pieces up to max_tokens, starting each new chunk with an overlap tail."""
    chunks: list[str] = []
    cur = ""
    for piece, joiner in pairs:
        if not cur:
            cur = piece
            continue
        candidate = cur + joiner + piece
        if estimate_tokens(candidate) <= max_tokens:
            cur = candidate
            continue
        chunks.append(cur)
        overlap = tail_overlap(cur, overlap_tokens)
        with_overlap = f"{overlap} {piece}" if overlap else piece
        cur = with_overlap if estimate_tokens(with_overlap) <= max_tokens else piece
    if cur:
        chunks.append(cur)
    return chunks


def _percentile(values: list[float], pct: int) -> float:
    ordered = sorted(values)
    return ordered[round(pct / 100 * (len(ordered) - 1))]


_STOP = set("""a an and are as at be but by for from has have he her his i in is it its of on or our she
that the their them there they this to was we were what when where which who will with you your not
can do does did so if then than also into about over more most such these those may might must should""".split())


def _content_words(sentence: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", sentence.lower()) if len(w) > 2 and w not in _STOP}


# --------------------------------------------------------------------------- strategies
# Each returns a list of dicts (chunk fields without index/token_count), plus warnings.

def _chunk_fixed(text: str, p: dict, ctx: dict) -> list[dict]:
    max_t, ov = p["max_tokens"], p["overlap_tokens"]
    pieces = hard_split(text, max(1, max_t - ov))
    out, prev = [], ""
    for piece in pieces:
        tail = tail_overlap(prev, ov)
        out.append({"content": f"{tail} {piece}" if tail else piece})
        prev = piece
    return out


def _chunk_recursive(text: str, p: dict, ctx: dict) -> list[dict]:
    pairs = recursive_split(text, p["max_tokens"], p.get("separators"))
    return [{"content": c} for c in pack(pairs, p["max_tokens"], p["overlap_tokens"])]


def _chunk_sentence(text: str, p: dict, ctx: dict) -> list[dict]:
    sents = split_sentences(text)
    n, o = p["sentences_per_chunk"], p["overlap_sentences"]
    out: list[dict] = []
    start = 0
    while start < len(sents):
        content = " ".join(sents[start:start + n])
        if estimate_tokens(content) > p["max_tokens"]:
            out.extend({"content": c} for c in pack(recursive_split(content, p["max_tokens"]), p["max_tokens"]))
        else:
            out.append({"content": content})
        if start + n >= len(sents):
            break
        start += n - o
    return out


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def _markdown_sections(text: str, levels: set[int]) -> list[tuple[list[str], str, bool]]:
    """Return (section_path, content, has_body) for each section."""
    sections: list[tuple[list[str], str, bool]] = []
    stack: list[tuple[int, str]] = []
    path: list[str] = []
    lines: list[str] = []
    has_body = False
    in_code = False

    def flush() -> None:
        content = "\n".join(lines).strip()
        if content:
            sections.append((list(path), content, has_body))

    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _MD_HEADING.match(line)
        if m and len(m.group(1)) in levels:
            flush()
            level = len(m.group(1))
            stack = [s for s in stack if s[0] < level] + [(level, m.group(2))]
            path = [t for _, t in stack]
            lines, has_body = [line], False
        else:
            lines.append(line)
            has_body = has_body or bool(line.strip())
    flush()
    return sections


def _chunk_markdown(text: str, p: dict, ctx: dict) -> list[dict]:
    out: list[dict] = []
    for path, content, has_body in _markdown_sections(text, set(p["heading_levels"])):
        if not has_body and path:
            continue  # heading with nothing under it (its children carry the path)
        for c in pack(recursive_split(content, p["max_tokens"]), p["max_tokens"], p["overlap_tokens"]):
            out.append({"content": c, "section_path": path})
    return out


_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][^.!?]{0,80})$")


def _heading_level(line: str) -> tuple[int, str] | None:
    s = line.strip()
    if not s or len(s) > 100:
        return None
    m = _MD_HEADING.match(s)
    if m:
        return len(m.group(1)), m.group(2)
    m = _NUMBERED_HEADING.match(s)
    if m:
        return m.group(1).count(".") + 1, s
    words = s.split()
    if 1 <= len(words) <= 8 and s.isupper() and re.search(r"[A-Z]", s) and not s.endswith((".", ":", ",")):
        return 1, s.title()
    return None


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") or s.count("\t") >= 2


def _split_table(table: str, max_tokens: int) -> list[str]:
    lines = table.split("\n")
    header_n = 2 if len(lines) > 1 and re.fullmatch(r"[\s|:\-]+", lines[1]) else 1
    header, rows = lines[:header_n], lines[header_n:]
    out, cur = [], []
    for row in rows:
        candidate = "\n".join(header + cur + [row])
        if cur and estimate_tokens(candidate) > max_tokens:
            out.append("\n".join(header + cur))
            cur = [row]
        else:
            cur.append(row)
    if cur or not out:
        out.append("\n".join(header + cur))
    return out


def _blank(line: str) -> bool:
    """No visible character: Word documents leave lines holding only a zero-width space or similar."""
    return not any(ch.isprintable() and not ch.isspace() for ch in line)


def _is_lead_in(text: str) -> bool:
    """A caption-like line before a table: 'Attendees:', 'Table 3 - Budget', 'Present'."""
    lines = [line for line in text.strip().split("\n") if line.strip()]
    return 0 < len(lines) <= 2 and (text.rstrip().endswith(":") and estimate_tokens(text) <= 60
                                    or estimate_tokens(text) <= 12)


def _chunk_structure(text: str, p: dict, ctx: dict) -> list[dict]:
    max_t, min_t, ov = p["max_tokens"], p["min_tokens"], p["overlap_tokens"]

    # 1. Blocks: heading / table / paragraph, each tagged with its section path
    blocks: list[tuple[str, str, list[str]]] = []      # (kind, text, path)
    stack: list[tuple[int, str]] = []
    para: list[str] = []
    table: list[str] = []

    def path() -> list[str]:
        return [t for _, t in stack]

    def flush_para() -> None:
        if para:
            blocks.append(("para", "\n".join(para).strip(), path()))
            para.clear()

    def flush_table() -> None:
        if table:
            if len(table) >= 2:
                blocks.append(("table", "\n".join(table), path()))
            else:
                para.extend(table)
            table.clear()

    in_code = False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and _is_table_line(line):
            flush_para()
            table.append(line.rstrip())
            continue
        flush_table()
        heading = None if in_code else _heading_level(line)
        if heading:
            flush_para()
            level, title = heading
            stack[:] = [s for s in stack if s[0] < level] + [(level, title)]
            blocks.append(("heading", line.strip(), path()))
        elif _blank(line) and not in_code:
            flush_para()
        else:
            para.append(line)
    flush_para()
    flush_table()

    # a short line introducing a table ('Attendees:') travels with the table: alone it is a passage that
    # matches the question but holds no answer, and the table it introduces never says what it lists
    leads: dict[int, str] = {}
    if p["keep_tables_whole"]:
        folded: list[tuple[str, str, list[str]]] = []
        for kind, block, bpath in blocks:
            if kind == "table" and folded and folded[-1][0] == "para" and folded[-1][2] == bpath \
                    and _is_lead_in(folded[-1][1]):
                lead = folded.pop()[1]
                leads[len(folded)] = lead            # the index the table is about to get
            folded.append((kind, block, bpath))
        blocks = folded

    # 2. Pack paragraphs within each section; tables become their own chunks
    out: list[dict] = []
    section: list[tuple[str, str]] = []
    section_path: list[str] = []
    state = {"has_body": False, "carry": ""}   # carry = headings with no text of their own yet

    def with_carry(text: str) -> str:
        """Prefix pending headings (e.g. '## Leave') to the next real content, when it fits."""
        carry = state["carry"]
        if carry:
            state["carry"] = ""
            candidate = carry + "\n\n" + text
            if estimate_tokens(candidate) <= max_t:
                return candidate
        return text

    def emit_section() -> None:
        if not section:
            return
        if not state["has_body"]:
            # a heading followed directly by a sub-heading or table: don't emit it alone
            heading = "\n\n".join(piece for piece, _ in section)
            state["carry"] = (state["carry"] + "\n\n" + heading) if state["carry"] else heading
            section.clear()
            return
        pieces = pack(section, max_t, ov)
        # merge a too-small trailing piece into the previous one when it fits
        if len(pieces) >= 2 and estimate_tokens(pieces[-1]) < min_t:
            merged = pieces[-2] + "\n\n" + pieces[-1]
            if estimate_tokens(merged) <= max_t:
                pieces[-2:] = [merged]
        pieces[0] = with_carry(pieces[0])
        out.extend({"content": c, "section_path": list(section_path)} for c in pieces)
        section.clear()
        state["has_body"] = False

    for n, (kind, block, bpath) in enumerate(blocks):
        if bpath != section_path:
            emit_section()
            section_path = bpath
        if kind == "table" and p["keep_tables_whole"]:
            emit_section()
            lead = leads.get(n)
            # the caption goes on every piece of a split table (rows further down still need to say what they
            # list), and its size is reserved so no piece goes over the limit
            budget = max(max_t - estimate_tokens(lead) - 1, max_t // 2) if lead else max_t
            for i, t in enumerate(_split_table(block, budget)):
                if lead:
                    t = lead + "\n\n" + t
                out.append({"content": with_carry(t) if i == 0 else t, "section_path": list(bpath),
                            "chunk_type": "table"})
        else:
            section.extend(recursive_split(block, max_t))
            state["has_body"] = state["has_body"] or kind != "heading"
    emit_section()
    if state["carry"]:  # document ends with headings only
        out.append({"content": state["carry"], "section_path": list(section_path)})

    if p.get("add_context_prefix"):
        title = ctx.get("title") or "Document"
        for c in out:
            c["context_prefix"] = " > ".join([title] + c.get("section_path", []))
    return out


def _chunk_page(text: str, p: dict, ctx: dict) -> list[dict]:
    pages = text.split("\f")
    if len(pages) == 1:
        ctx["warnings"].append("No page breaks (form feed) found, so the text is treated as one page.")
    out: list[dict] = []
    for number, page in enumerate(pages, start=1):
        for c in pack(recursive_split(page, p["max_tokens"]), p["max_tokens"]):
            out.append({"content": c, "page": number})
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _chunk_semantic(text: str, p: dict, ctx: dict) -> list[dict]:
    sents = split_sentences(text)
    if len(sents) <= 1:
        return [{"content": c} for c in pack(recursive_split(text, p["max_tokens"]), p["max_tokens"])]
    dists = None
    if ctx.get("embed"):
        # topic change = drop in embedding similarity between neighbouring sentences
        try:
            vectors = ctx["embed"](sents)
            dists = [1 - _cosine(a, b) for a, b in zip(vectors, vectors[1:])]
        except Exception as exc:           # e.g. the local model is down: fall back, don't fail the document
            ctx["warnings"].append(f"Embeddings unavailable ({str(exc)[:80]}); measured topic change by word overlap.")
    else:
        ctx["warnings"].append("Preview measures topic change by word overlap between sentences; "
                               "the ingestion worker uses the knowledge base's local embedding model.")
    if dists is None:
        words = [_content_words(s) for s in sents]
        dists = []
        for a, b in zip(words, words[1:]):
            union = a | b
            dists.append(1 - (len(a & b) / len(union) if union else 1))
    threshold = _percentile(dists, p["breakpoint_percentile"])

    out: list[dict] = []
    cur = [sents[0]]
    for i in range(1, len(sents)):
        cur_text = " ".join(cur)
        too_big = estimate_tokens(cur_text + " " + sents[i]) > p["max_tokens"]
        # a zero distance (same words / same meaning) is never a topic change, even if the threshold is 0
        topic_shift = dists[i - 1] >= threshold and dists[i - 1] > 1e-6 and estimate_tokens(cur_text) >= p["min_tokens"]
        if too_big or topic_shift:
            out.append({"content": cur_text})
            cur = [sents[i]]
        else:
            cur.append(sents[i])
    out.append({"content": " ".join(cur)})

    final: list[dict] = []
    for c in out:  # a single very long sentence can still exceed the limit
        if estimate_tokens(c["content"]) > p["max_tokens"]:
            final.extend({"content": x} for x in pack(recursive_split(c["content"], p["max_tokens"]), p["max_tokens"]))
        else:
            final.append(c)
    return final


def _chunk_parent_child(text: str, p: dict, ctx: dict) -> list[dict]:
    parents = _chunk_structure(text, {"max_tokens": p["parent_max_tokens"], "min_tokens": 0,
                                      "overlap_tokens": 0, "keep_tables_whole": True,
                                      "add_context_prefix": False}, ctx)
    out: list[dict] = []
    for parent in parents:
        parent_pos = len(out)
        out.append({**parent, "level": 1})
        children = pack(recursive_split(parent["content"], p["child_max_tokens"]),
                        p["child_max_tokens"], p["child_overlap_tokens"])
        for child in children:
            out.append({"content": child, "section_path": parent.get("section_path", []),
                        "chunk_type": parent.get("chunk_type", "text"), "parent_pos": parent_pos})
    return out


_CODE_BOUNDARY = re.compile(
    r"^(?:(?:async\s+)?def |class |function |export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|interface|type)\b"
    r"|func |fn |pub\s+(?:fn|struct|enum|trait) |interface |impl |(?:public|private|protected|internal|static)\s)")
_CODE_NAME = re.compile(r"(?:def|class|function|func|fn|interface|impl|struct|enum|trait|type|const)\s+([A-Za-z_]\w*)")
_CODE_PREAMBLE = ("@", "#", "//", "/*", "*", '"""', "'''")


def _chunk_code(text: str, p: dict, ctx: dict) -> list[dict]:
    blocks: list[str] = []
    cur: list[str] = []
    for line in text.split("\n"):
        if _CODE_BOUNDARY.match(line) and any(l.strip() for l in cur):
            carry: list[str] = []   # keep decorators and comments with the definition below them
            while cur and cur[-1].strip() and cur[-1].lstrip().startswith(_CODE_PREAMBLE):
                carry.insert(0, cur.pop())
            if any(l.strip() for l in cur):
                blocks.append("\n".join(cur).strip("\n"))
            cur = carry + [line]
        else:
            cur.append(line)
    if any(l.strip() for l in cur):
        blocks.append("\n".join(cur).strip("\n"))

    pairs: list[tuple[str, str]] = []
    for block in blocks:
        pairs.extend(recursive_split(block, p["max_tokens"], ["\n\n", "\n"], "\n\n"))
    out = []
    for c in pack(pairs, p["max_tokens"], p["overlap_tokens"]):
        names = _CODE_NAME.findall(c)[:5]
        out.append({"content": c, "chunk_type": "code", "section_path": names})
    return out


def _chunk_qa(text: str, p: dict, ctx: dict) -> list[dict]:
    pattern = re.compile(p["question_pattern"], re.IGNORECASE)
    groups: list[list[str]] = []
    cur: list[str] = []
    for line in text.split("\n"):
        if pattern.match(line.strip()):
            if any(l.strip() for l in cur):
                groups.append(cur)
            cur = [line.strip()]
        else:
            cur.append(line)
    if any(l.strip() for l in cur):
        groups.append(cur)

    if not any(pattern.match(g[0].strip()) for g in groups):
        ctx["warnings"].append("No questions matched question_pattern; fell back to recursive chunking.")
        return _chunk_recursive(text, {"max_tokens": p["max_tokens"], "overlap_tokens": 0}, ctx)

    out: list[dict] = []
    for g in groups:
        question = g[0].strip()
        is_q = bool(pattern.match(question))
        body = "\n".join(g).strip()
        if estimate_tokens(body) <= p["max_tokens"] or not is_q:
            out.append({"content": body, "chunk_type": "qa" if is_q else "text",
                        "section_path": [question[:80]] if is_q else []})
            continue
        # long answer: split it, and repeat the question at the top of each part
        answer = "\n".join(g[1:]).strip()
        budget = max(1, p["max_tokens"] - estimate_tokens(question) - 1)
        for part in pack(recursive_split(answer, budget), budget):
            out.append({"content": f"{question}\n{part}", "chunk_type": "qa", "section_path": [question[:80]]})
    return out


def _parse_rows(text: str) -> list[list[str]]:
    lines = [l for l in text.split("\n") if l.strip()]
    if lines and sum(l.strip().startswith("|") for l in lines) >= len(lines) * 0.8:
        rows = []
        for l in lines:
            cells = [c.strip() for c in l.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue  # markdown separator row
            rows.append(cells)
        return rows
    sample = "\n".join(lines[:20])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    return [r for r in csv.reader(io.StringIO("\n".join(lines)), dialect) if any(c.strip() for c in r)]


def _table_sections(text: str) -> list[tuple[list[str], str]]:
    """Split on Markdown headings (e.g. '## Sheet: Governors' from the Excel parser), so every
    sheet or section keeps its own header row and name."""
    sections: list[tuple[list[str], str]] = []
    path: list[str] = []
    buf: list[str] = []
    for line in text.split("\n"):
        m = _MD_HEADING.match(line.strip())
        if m:
            if any(l.strip() for l in buf):
                sections.append((path, "\n".join(buf)))
            path, buf = [m.group(2).strip()], []
        else:
            buf.append(line)
    if any(l.strip() for l in buf):
        sections.append((path, "\n".join(buf)))
    return sections


def _chunk_table(text: str, p: dict, ctx: dict) -> list[dict]:
    out: list[dict] = []
    found_table = False
    for path, body in _table_sections(text):
        rows = _parse_rows(body)
        if len(rows) >= 2:
            found_table = True
            out.extend({**c, "section_path": path + c["section_path"]} for c in _chunk_one_table(rows, p, ctx))
        elif body.strip():   # text between tables, e.g. notes under a sheet heading
            out.extend({**c, "section_path": path}
                       for c in _chunk_recursive(body, {"max_tokens": p["max_tokens"], "overlap_tokens": 0}, ctx))
    if not found_table:
        ctx["warnings"].append("Fewer than two table rows found; fell back to recursive chunking.")
        return _chunk_recursive(text, {"max_tokens": p["max_tokens"], "overlap_tokens": 0}, ctx)
    return out


def _chunk_one_table(rows: list[list[str]], p: dict, ctx: dict) -> list[dict]:
    header, data = rows[0], rows[1:]

    def render(group: list[list[str]]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(group)
        return buf.getvalue().strip()

    out: list[dict] = []
    i = 0
    while i < len(data):
        n = p["rows_per_chunk"]
        group = data[i:i + n]
        while len(group) > 1 and estimate_tokens(render(group)) > p["max_tokens"]:
            n = max(1, n // 2)
            group = data[i:i + n]
        content = render(group)
        label = f"rows {i + 1}-{i + len(group)}"
        if estimate_tokens(content) > p["max_tokens"]:   # one row alone is too big: split its text
            ctx["warnings"].append(f"Row {i + 1} is longer than max_tokens and was split.")
            for part in pack(recursive_split(content, p["max_tokens"]), p["max_tokens"]):
                out.append({"content": part, "chunk_type": "table", "section_path": [label]})
        else:
            out.append({"content": content, "chunk_type": "table", "section_path": [label]})
        i += len(group)
    return out


# --------------------------------------------------------------------------- automatic selection

CODE_EXTENSIONS = {".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".cs", ".cpp", ".cc",
                   ".c", ".h", ".hpp", ".rb", ".php", ".kt", ".swift", ".scala", ".sql", ".sh", ".ps1"}
TABLE_EXTENSIONS = {".csv", ".tsv"}
MARKDOWN_EXTENSIONS = {".md", ".markdown"}

_CODE_LINE = re.compile(
    r"^\s*(?:def |class |async def |import |from \S+ import |function |const |let |var |return\b|if\s*\(|"
    r"for\s*\(|while\s*\(|public |private |protected |#include|package |func |fn |@\w+|[{}\])]+\s*;?\s*$)"
    r"|[;{]\s*$")


def _extension(filename: str | None) -> str:
    return "." + filename.rsplit(".", 1)[-1].lower() if filename and "." in filename else ""


def content_signals(text: str, filename: str | None = None) -> dict:
    """Cheap measurements of what a document looks like. No LLM involved."""
    lines = [l for l in text.split("\n") if l.strip()]
    n = max(len(lines), 1)

    # tables: the same number of delimiters on most lines, or Markdown pipe rows
    best_table = 0.0
    for delim, min_count in ((",", 2), ("\t", 1), (";", 2)):
        counts = [l.count(delim) for l in lines]
        nonzero = [c for c in counts if c >= min_count]
        if nonzero:
            mode = max(set(nonzero), key=nonzero.count)
            best_table = max(best_table, sum(c == mode for c in counts) / n)
    pipe_ratio = sum(l.strip().startswith("|") for l in lines) / n

    qa_pattern = re.compile(DEFAULT_PARAMS["qa"]["question_pattern"], re.IGNORECASE)
    is_q = [bool(qa_pattern.match(l.strip())) for l in lines]
    qa_pairs = sum(1 for i, q in enumerate(is_q) if q and i + 1 < len(is_q) and not is_q[i + 1])
    paragraphs = max(len([b for b in _PARA_RE.split(text) if b.strip()]), 1)

    pages = text.split("\f")
    md_headings = sum(1 for l in lines if _MD_HEADING.match(l.strip()))
    other_headings = sum(1 for l in lines if not _MD_HEADING.match(l.strip()) and _heading_level(l))
    tokens = estimate_tokens(text)
    return {
        "extension": _extension(filename),
        "lines": len(lines),
        "tokens": tokens,
        "table_ratio": round(max(best_table, pipe_ratio) if len(lines) >= 3 else 0.0, 2),
        "code_ratio": round(sum(bool(_CODE_LINE.search(l)) for l in lines) / n, 2),
        "qa_pairs": qa_pairs,
        "qa_ratio": round(qa_pairs / paragraphs, 2),
        "pages": len(pages),
        "avg_page_tokens": round(tokens / len(pages)),
        "markdown_headings": md_headings,
        "other_headings": other_headings,
        "has_tables": pipe_ratio > 0,
    }


def choose_method(text: str, filename: str | None = None, params: dict | None = None) -> dict:
    """Decide which chunking method suits this document. Rules run in order; the first match wins."""
    p = merged_params("auto", params)
    s = content_signals(text, filename)
    ext = s["extension"]

    def pick(method: str, reason: str, confidence: float) -> dict:
        return {"method": method, "reason": reason, "confidence": round(min(max(confidence, 0.0), 1.0), 2),
                "signals": s}

    if ext in TABLE_EXTENSIONS:
        return pick("table", f"{ext} file (tabular data)", 0.97)
    if s["table_ratio"] >= p["table_ratio"]:
        return pick("table", f"{s['table_ratio']:.0%} of lines are table rows", s["table_ratio"])
    if ext in CODE_EXTENSIONS:
        return pick("code", f"{ext} source file", 0.95)
    if s["code_ratio"] >= p["code_ratio"]:
        return pick("code", f"{s['code_ratio']:.0%} of lines look like code", s["code_ratio"])
    if s["qa_pairs"] >= p["qa_min_pairs"] and s["qa_ratio"] >= p["qa_ratio"]:
        return pick("qa", f"{s['qa_pairs']} question-and-answer pairs", 0.6 + min(s["qa_ratio"], 1) * 0.35)
    if s["pages"] >= 3 and s["avg_page_tokens"] <= p["short_page_tokens"]:
        return pick("page", f"{s['pages']} short pages (about {s['avg_page_tokens']} tokens each), "
                            "like slides or forms", 0.8)
    if s["tokens"] <= p["short_doc_tokens"]:
        return pick("recursive", f"short document ({s['tokens']} tokens) kept as one or two chunks", 0.9)
    if s["markdown_headings"] >= p["min_headings"] and (ext in MARKDOWN_EXTENSIONS or s["other_headings"] == 0) \
            and not s["has_tables"]:
        return pick("markdown", f"Markdown with {s['markdown_headings']} headings", 0.85)
    headings = s["markdown_headings"] + s["other_headings"]
    if headings >= p["min_headings"] or s["has_tables"]:
        detail = f"{headings} headings" + (" and tables" if s["has_tables"] else "")
        return pick("structure", f"structured document with {detail}", 0.8)
    if s["tokens"] >= p["long_prose_tokens"]:
        return pick("parent_child", f"long prose ({s['tokens']:,} tokens) without headings: small chunks "
                                    "for search, larger sections for answers", 0.7)
    return pick("recursive", "plain prose without clear structure", 0.6)


_DISPATCH = {
    "fixed": _chunk_fixed, "recursive": _chunk_recursive, "sentence": _chunk_sentence,
    "structure": _chunk_structure, "markdown": _chunk_markdown, "page": _chunk_page,
    "semantic": _chunk_semantic, "parent_child": _chunk_parent_child, "code": _chunk_code,
    "qa": _chunk_qa, "table": _chunk_table,
}


_WS = re.compile(r"\s+")


def _normalised(text: str) -> tuple[str, list[int]]:
    """Text with every whitespace run collapsed to one space, lower-cased, plus each character's
    position in the original."""
    out, where = [], []
    for m in re.finditer(r"\s+|\S+", text):
        if m.group().isspace():
            if out and out[-1] != " ":
                out.append(" ")
                where.append(m.start())
        else:
            out.extend(m.group().lower())
            where.extend(range(m.start(), m.end()))
    return "".join(out), where


def locate_span(text: str, content: str) -> tuple[int, int] | None:
    """Where a passage sits in its document's text: (start, end) character positions in `text`, found
    whitespace- and case-insensitively, or None. Used to highlight a citation in the source (change 0008)."""
    body = _WS.sub(" ", (content or "").lower()).strip()
    if len(body) < 8:
        return None
    norm, where = _normalised(text)
    for offset in (0, 40, 120):                     # a chunker may prepend a heading or context line
        probe = body[offset:offset + 80].strip()
        if len(probe) < 12:
            continue
        hit = norm.find(probe)
        if hit < 0:
            continue
        hit = max(hit - offset, 0) if norm[max(hit - offset, 0):hit] == body[:offset] else hit
        tail = body[-60:].strip()
        end = norm.find(tail, hit)
        last = (end + len(tail) - 1) if end >= 0 else min(hit + len(probe) - 1, len(where) - 1)
        return where[hit], where[min(last, len(where) - 1)] + 1
    return None


def assign_pages(text: str, raw: list[dict]) -> int:
    """Give chunks without a page their first and last page, by finding them in the original text
    and counting form feeds before them. Works for any chunker; chunks it can't find keep no page.
    Returns how many chunks got a page."""
    if "\f" not in text:
        return 0
    norm, where = _normalised(text)
    breaks = [i for i, ch in enumerate(text) if ch == "\f"]

    def page_at(pos: int) -> int:
        lo, hi = 0, len(breaks)
        while lo < hi:                      # number of form feeds before pos
            mid = (lo + hi) // 2
            if breaks[mid] < pos:
                lo = mid + 1
            else:
                hi = mid
        return lo + 1

    def find(probe: str, start: int) -> int:
        i = norm.find(probe, start)
        return i if i >= 0 or start == 0 else norm.find(probe)

    cursor, found = 0, 0
    for r in raw:
        if r.get("page"):                  # the page chunker sets it itself
            continue
        body = _WS.sub(" ", r["content"].lower()).strip()
        if len(body) < 8:
            continue
        hit = -1
        for offset in (0, 40, 120):          # a chunker may prepend a heading or trim the start
            probe = body[offset:offset + 60].strip()
            if len(probe) >= 12 and (hit := find(probe, cursor)) >= 0:
                hit = max(hit - offset, 0)
                break
        if hit < 0:
            continue
        tail = body[-60:].strip()
        end = norm.find(tail, hit)
        end_pos = where[min(end + len(tail) - 1, len(where) - 1)] if end >= 0 else where[hit]
        r["page"] = page_at(where[hit])
        r["page_end"] = max(page_at(end_pos), r["page"])
        cursor, found = hit, found + 1
    return found


def chunk_text(method: str, params: dict | None, text: str, title: str | None = None,
               filename: str | None = None, embed=None) -> ChunkResult:
    """Chunk text with a strategy. Raises ValueError if the parameters are invalid.
    `embed`, if given, turns a list of sentences into vectors; the semantic method then splits where
    neighbouring sentences stop being similar (otherwise it uses word overlap, as the console preview does).

    With method "auto", the content decides the method (see choose_method); the result's
    method and params are the chosen ones, and result.decision says why.
    """
    errors = validate_params(method, params or {})
    if errors:
        raise ValueError("; ".join(errors))
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if method == "auto":
        if not text.strip():
            return ChunkResult("auto", merged_params("auto", params), [], ["The text is empty."])
        decision = choose_method(text, filename or title, params)
        chosen = decision["method"]
        overrides = merged_params("auto", params)["overrides"].get(chosen, {})
        result = chunk_text(chosen, overrides, text, title=title, filename=filename, embed=embed)
        result.decision = decision
        return result
    p = merged_params(method, params)
    title = readable_title(title)
    ctx = {"title": title, "warnings": [], "embed": embed}   # embed(list[str]) -> vectors, for semantic
    if not text.strip():
        return ChunkResult(method, p, [], ["The text is empty."])

    raw = [r for r in _DISPATCH[method](text, p, ctx) if r["content"].strip()]
    assign_pages(text, raw)          # PDFs and slides: page numbers for every chunking method
    if title:
        # Every chunk carries where it came from ("Governor Roster 03 14 2024 > Sheet: Governors > rows 1-25").
        # It is embedded and keyword-indexed with the chunk, so rows of names or a slide's bullets
        # stay findable by what the document is about.
        for r in raw:
            if not r.get("context_prefix"):
                parts = [title] + list(r.get("section_path") or []) + ([f"page {r['page']}"] if r.get("page") else [])
                r["context_prefix"] = " > ".join(parts)
            elif r.get("page") and " > page " not in r["context_prefix"]:
                # a chunker that writes its own label (structure) runs before pages are known
                r["context_prefix"] += f" > page {r['page']}"
    chunks: list[Chunk] = []
    pos_to_index: dict[int, int] = {}
    for pos, r in enumerate(raw):
        pos_to_index[pos] = len(chunks)
        chunks.append(Chunk(
            index=len(chunks),
            content=r["content"].strip(),
            token_count=estimate_tokens(r["content"]),
            chunk_type=r.get("chunk_type", "text"),
            level=r.get("level", 0),
            parent_index=pos_to_index.get(r["parent_pos"]) if "parent_pos" in r else None,
            section_path=r.get("section_path", []),
            page=r.get("page"),
            page_end=r.get("page_end", r.get("page")),
            context_prefix=r.get("context_prefix"),
        ))
    return ChunkResult(method, p, chunks, ctx["warnings"])
