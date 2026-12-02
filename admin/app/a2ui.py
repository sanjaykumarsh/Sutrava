"""Answers as A2UI 1.0 messages (change 0040).

A2UI (Agent-to-User Interface, https://a2ui.org) lets an agent describe a screen as data; the app that shows it
draws it with its own native components from a catalog it trusts. Sutrava speaks version 1.0 as an agent:

- `POST /v1/chat` with `format: "a2ui"` turns the answer's events into A2UI messages: one `createSurface`, then
  `updateDataModel` as the answer streams in, then `updateComponents` once it is complete.
- `POST /v1/a2ui/actions` takes what the renderer sends back (an `action` from a button, or an `error`).

Only the standard **basic catalog** is used, so any stock A2UI renderer (Lit, React, Angular, Flutter, SwiftUI)
can draw an answer without a Sutrava-specific catalog. All model and document text goes into the data model and
is shown by `Text` components, which the basic catalog defines as simple Markdown *without* HTML, images or links:
no text from a document or a model ever becomes a component, a property name, a URL or code. The component tree
below is fixed and written here, not by a model.
"""
from __future__ import annotations

import uuid

PROTOCOL = "1.0"
CATALOG = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"
FLUSH_CHARS = 120             # send the growing answer text after at least this many new characters
QUOTE_CHARS = 300
ACTIONS = ("open_source", "rate")


def message(kind: str, body: dict) -> dict:
    return {"version": PROTOCOL, kind: body}


def _text(cid: str, text, variant: str | None = None, **extra) -> dict:
    c = {"id": cid, "component": "Text", "text": text, **extra}
    if variant:
        c["variant"] = variant
    return c


def _button(cid: str, label_id: str, name: str, context: dict, user_message: str, variant: str = "default") -> dict:
    return {"id": cid, "component": "Button", "child": label_id, "variant": variant,
            "action": {"event": {"name": name, "userMessage": user_message, "context": context}}}


# Shown while the answer streams; ROOT_DONE adds the parts that only exist once it is complete.
ROOT_STREAMING = ["answer_text", "status"]


def answer_components(root: list[str]) -> list[dict]:
    """The answer screen. `root` lists which top-level parts are shown."""
    return [
        {"id": "root", "component": "Column", "children": root},
        _text("answer_text", {"@path": "/answer/text"}, **{"@accessibility": {"live": "polite"}}),
        _text("status", {"@path": "/answer/status"}, "caption"),
        _text("notice", {"@path": "/answer/notice"}, "caption"),
        _text("calculation", {"@path": "/answer/calculation"}, "caption"),
        _text("check", {"@path": "/answer/check"}, "caption"),
        {"id": "sources_divider", "component": "Divider"},
        _text("sources_title", "**Sources**"),
        {"id": "sources", "component": "List", "children": {"path": "/citations", "componentId": "source"}},
        # one card per cited source; paths inside the template are relative to that citation
        {"id": "source", "component": "Card", "child": "source_body"},
        {"id": "source_body", "component": "Column", "children": ["source_title", "source_where", "source_quote",
                                                                   "source_open"]},
        _text("source_title", {"@path": "label"}),
        _text("source_where", {"@path": "where"}, "caption"),
        _text("source_quote", {"@path": "quote"}, "caption"),
        _button("source_open", "source_open_label", "open_source",
                {"document_id": {"@path": "document_id"}, "chunk_id": {"@path": "chunk_id"}},
                "Opened a source", "borderless"),
        _text("source_open_label", "Open source"),
        {"id": "feedback", "component": "Row", "children": ["rate_up", "rate_down", "rated"], "align": "center"},
        _button("rate_up", "rate_up_label", "rate", {"message_id": {"@path": "/answer/message_id"}, "rating": 1},
                "Rated the answer helpful"),
        _text("rate_up_label", "Helpful"),
        _button("rate_down", "rate_down_label", "rate", {"message_id": {"@path": "/answer/message_id"}, "rating": -1},
                "Rated the answer not helpful"),
        _text("rate_down_label", "Not helpful"),
        _text("rated", {"@path": "/answer/rated"}, "caption"),
    ]


def _citation(c: dict) -> dict:
    where = " · ".join(p for p in (c.get("section"), f"page {c['page']}" if c.get("page") else None,
                                   c.get("file") if c.get("file") != c.get("title") else None) if p)
    return {"n": c["n"], "label": f"[{c['n']}] {c.get('title') or c.get('file') or 'Source'}", "where": where,
            "quote": (c.get("quote") or "")[:QUOTE_CHARS], "document_id": c["document_id"], "chunk_id": c["chunk_id"]}


def _model_status(model: str | None, local: bool, cached: bool = False) -> str:
    if not model or model == "none":
        return ""
    where = "a local model" if local or model.startswith("ollama:") else "a cloud model"
    return f"{'Repeated answer from' if cached else 'Answered by'} {where} ({model})"


class AnswerSurface:
    """Turns the events of answer.answer() into A2UI 1.0 messages, one event at a time."""

    def __init__(self) -> None:
        self.surface_id: str | None = None
        self.text = ""
        self.sent = 0
        self.local = False
        self.status = ""
        self.has_notice = False

    def _data(self, path: str, value) -> dict:
        return message("updateDataModel", {"surfaceId": self.surface_id, "path": path, "value": value})

    def _flush(self) -> list[dict]:
        self.sent = len(self.text)
        return [self._data("/answer/text", self.text)]

    def feed(self, ev: dict) -> list[dict]:
        kind = ev.get("type")
        if kind == "meta":
            # unique for the renderer's lifetime: one trace per answer
            self.surface_id = f"answer-{ev.get('trace_id') or uuid.uuid4()}"
            return [message("createSurface", {
                "surfaceId": self.surface_id, "catalogId": CATALOG,
                "components": answer_components(ROOT_STREAMING),
                "dataModel": {"answer": {"text": "", "status": "Searching the documents…", "notice": "",
                                         "calculation": "", "check": "", "rated": "", "message_id": None,
                                         "conversation_id": ev.get("conversation_id")},
                              "citations": []}})]
        if self.surface_id is None:
            return []
        if kind == "model":
            self.local = bool(ev.get("local"))
            self.status = _model_status(ev.get("model"), self.local, bool(ev.get("cached")))
            return [self._data("/answer/status", self.status or "Answering…")]
        if kind == "delta":
            self.text += ev.get("text") or ""
            return self._flush() if len(self.text) - self.sent >= FLUSH_CHARS else []
        if kind == "replace":                      # sensitive numbers masked after streaming (change 0011)
            self.text = ev.get("text") or ""
            return self._flush()
        if kind == "error":
            self.has_notice = True
            return [self._data("/answer/notice", str(ev.get("message") or "")[:500])]
        if kind == "sql":
            rows = ev.get("rows")
            return [self._data("/answer/calculation",
                               f"Calculated from the spreadsheet {ev.get('dataset')} "
                               f"({rows} row{'' if rows == 1 else 's'}).")]
        if kind == "check":
            unsupported, checked = len(ev.get("unsupported") or []), ev.get("checked") or 0
            note = ("Every checked sentence was found in its sources." if not unsupported
                    else f"{unsupported} of {checked} sentences were not found in the sources they cite.")
            return [self._data("/answer/check", note)]
        if kind == "done":
            return self._done(ev)
        return []

    def _done(self, ev: dict) -> list[dict]:
        out = self._flush()
        citations = [_citation(c) for c in ev.get("citations") or []]
        root = ["answer_text", "status"]
        out += [self._data("/citations", citations),
                self._data("/answer/message_id", ev.get("message_id")),
                self._data("/answer/conversation_id", ev.get("conversation_id"))]
        status = self.status or _model_status(ev.get("model"), ev.get("privacy_mode") == "local_only")
        if ev.get("withheld_confidential"):
            status += (" · " if status else "") + "confidential sources were left out of this cloud answer"
        out.append(self._data("/answer/status", status))
        if self.has_notice:
            root.append("notice")
        if ev.get("sql"):
            root.append("calculation")
        if ev.get("check"):
            root.append("check")
        if citations:
            root += ["sources_divider", "sources_title", "sources"]
        if ev.get("message_id"):
            root.append("feedback")
        out.append(message("updateComponents", {"surfaceId": self.surface_id,
                                                "components": [{"id": "root", "component": "Column",
                                                                "children": root}]}))
        return out


def answer_messages(events) -> tuple[list[dict], dict]:
    """All A2UI messages for a finished answer, and its `done` event (for the plain JSON reply)."""
    surface, out, done = AnswerSurface(), [], {}
    for ev in events:
        if ev.get("type") == "done":
            done = ev
        out += surface.feed(ev)
    return out, done


def source_surface(doc: dict, passage: dict | None) -> list[dict]:
    """The reply to an `open_source` action: a new surface with the cited passage (or the document's start)."""
    sid = f"source-{uuid.uuid4()}"
    where = " · ".join(p for p in (doc.get("file"), f"page {passage['page_start']}" if passage
                                   and passage.get("page_start") else None) if p)
    return [message("createSurface", {
        "surfaceId": sid, "catalogId": CATALOG,
        "components": [
            {"id": "root", "component": "Card", "child": "body"},
            {"id": "body", "component": "Column", "children": ["title", "where", "passage"]},
            _text("title", {"@path": "/source/title"}),
            _text("where", {"@path": "/source/where"}, "caption"),
            _text("passage", {"@path": "/source/text"}),
        ],
        "dataModel": {"source": {"title": f"**{doc.get('title') or doc.get('file') or 'Source'}**",
                                 "where": where, "text": doc["text"]}}})]


def rated(surface_id: str, rating: int) -> list[dict]:
    return [message("updateDataModel", {"surfaceId": surface_id, "path": "/answer/rated",
                                        "value": "Thanks: marked helpful." if rating > 0
                                        else "Thanks: marked not helpful."})]
