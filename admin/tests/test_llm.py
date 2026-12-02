"""Fallback chain, citations and prompt rendering (no network: providers are replaced)."""
import pytest

from app import answer, llm


@pytest.fixture
def fake(monkeypatch):
    calls = []
    behaviour = {}

    def make(provider):
        def run(model, system, messages, temperature, max_tokens, timeout):
            calls.append(model.label)
            mode = behaviour.get(model.label, "ok")
            if mode == "fail":
                raise llm.LLMError(f"{model.label} HTTP 503: overloaded")
            yield {"type": "delta", "text": f"answer from {model.name}"}
            if mode == "cut":
                raise llm.LLMError("connection reset")
            yield {"type": "done", "usage": {"input": 10, "output": 5}}
        return run

    monkeypatch.setattr(llm, "PROVIDERS", {p: make(p) for p in ("gemini", "openrouter", "ollama")})
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm, "OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm, "_breaker", {})
    return calls, behaviour


CHAIN = llm.parse_chain("gemini:g,openrouter:o/r,ollama:local:3b")


def test_parse_chain():
    assert [m.label for m in CHAIN] == ["gemini:g", "openrouter:o/r", "ollama:local:3b"]
    assert CHAIN[2].name == "local:3b" and CHAIN[2].local
    with pytest.raises(ValueError):
        llm.parse_chain("bard:x")


def test_first_model_answers_when_healthy(fake):
    out = llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])
    assert out["model"] == "gemini:g" and out["fallback_reason"] is None and out["text"] == "answer from g"
    assert fake[0] == ["gemini:g"]


def test_falls_through_to_next_model_and_records_why(fake):
    calls, behaviour = fake
    behaviour["gemini:g"] = "fail"
    out = llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])
    assert out["model"] == "openrouter:o/r" and "503" in out["fallback_reason"]
    behaviour["openrouter:o/r"] = "fail"
    llm._breaker.clear()
    out = llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])
    assert out["model"] == "ollama:local:3b"


def test_breaker_skips_recently_failed_model(fake):
    calls, behaviour = fake
    behaviour["gemini:g"] = "fail"
    llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])
    behaviour["gemini:g"] = "ok"                     # recovered, but the breaker is still open
    calls.clear()
    out = llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])
    assert calls == ["openrouter:o/r"] and "skipped" in out["fallback_reason"]


def test_failure_mid_answer_is_reported_not_switched(fake):
    calls, behaviour = fake
    behaviour["gemini:g"] = "cut"
    events = list(llm.stream_with_fallback(CHAIN, "sys", [{"role": "user", "content": "q"}]))
    assert [e["type"] for e in events] == ["model", "delta", "error", "done"]
    assert calls == ["gemini:g"]                      # never glued to a second model's answer


def test_empty_response_falls_through(fake, monkeypatch):
    def empty(model, system, messages, temperature, max_tokens, timeout):
        yield {"type": "done", "usage": {"input": 7, "output": 0}}
    monkeypatch.setitem(llm.PROVIDERS, "gemini", empty)
    out = llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])
    assert out["model"] == "openrouter:o/r" and "empty response" in out["fallback_reason"]


def test_all_failing_raises(fake):
    calls, behaviour = fake
    for m in CHAIN:
        behaviour[m.label] = "fail"
    with pytest.raises(llm.LLMError, match="No model could answer"):
        llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])


def test_unconfigured_provider_is_skipped(fake, monkeypatch):
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "")
    out = llm.complete(CHAIN, "sys", [{"role": "user", "content": "q"}])
    assert out["model"] == "openrouter:o/r" and "not configured" in out["fallback_reason"]


def _src(cls, kw=None, title="Notes", file="notes.docx"):
    return {"classification": cls, "keyword_rank": kw, "title": title, "external_id": file}


OFFER = dict(title="job_offer_letter", file="job_offer_letter.pdf")
GOVERNORS = dict(title="Board_governer_list_2024", file="Board_governer_list_2024.xls")


@pytest.mark.parametrize("results,history,question,synonyms,mode,kept,withheld", [
    ([_src("internal"), _src("internal")], False, "q", [], "standard", 2, 0),
    # ranks first and matches the keywords, and no ordinary source does -> local
    ([_src("confidential", kw=1), _src("internal")], False, "q", [], "local_only", 2, 0),
    # ranks first on similarity alone, and nothing else matches the words either -> local (the bank letter case)
    ([_src("confidential"), _src("internal")], False, "Which bank holds the main account?", [], "local_only", 2, 0),
    # ranks first on similarity alone, but an ordinary source matches the question's words -> withheld
    ([_src("confidential", **OFFER), _src("internal", kw=1)], False, "What is the legal name of the organisation?", [],
     "standard", 1, 1),
    # ranks first on one shared word, but the by-laws match the keywords too -> withheld
    ([_src("confidential", kw=7, **GOVERNORS), _src("internal"), _src("internal", kw=1)], False,
     "How many Voting Governors are on the Board?", [], "standard", 2, 1),
    # ranks first with the best keyword match; an ordinary source matches worse -> local
    ([_src("confidential", kw=1), _src("internal", kw=5)], False, "Which bank holds the main account?", [],
     "local_only", 2, 0),
    # the question names the document -> local, even without a keyword match
    ([_src("confidential", **OFFER), _src("internal", kw=1)], False, "Which position is offered in the offer letter?", [],
     "local_only", 2, 0),
    # named through a glossary synonym (governor -> governer)
    ([_src("internal", kw=1), _src("confidential", kw=3, **GOVERNORS)], False, "Show the governor list", ["governer"],
     "local_only", 2, 0),
    # named anywhere in the results counts
    ([_src("internal")] * 3 + [_src("confidential", kw=2, **OFFER)], False, "the offer letter", [],
     "local_only", 4, 0),
    # a synonym isn't a second word: "governor" + glossary "governer" is still one word of the title
    ([_src("confidential", kw=3, **GOVERNORS), _src("internal", kw=1)], False, "How many governors are there?",
     ["governer", "board of governors"], "standard", 1, 1),
    # words in many titles (the organisation's name) don't count
    ([_src("internal"), _src("confidential", title="RIVERSIDE_CENTRE_fund_raising_receipts", file="receipts.docx")], False,
     "What is the address of Riverside Centre?", [], "standard", 1, 1),
    ([_src("internal")], True, "q", [], "local_only", 1, 0),                          # private conversation
])
def test_privacy_routing(results, history, question, synonyms, mode, kept, withheld):
    got_mode, got_results, got_withheld = answer.choose_privacy(results, {"confidential", "restricted"}, history,
                                                                question=question, synonyms=synonyms,
                                                                common={"riverside", "centre"})
    assert (got_mode, len(got_results), got_withheld) == (mode, kept, withheld)
    if mode == "standard":        assert all(r["classification"] == "internal" for r in got_results)   # cloud never sees secrets


def _txt(cls, content, **kw):
    return {**_src(cls, **kw), "content": content}


# change 0032: a name the question asks about that only a confidential source holds keeps that source
# (made-up names: a couple listed on one row of a member list)
WIKI = "Dr. Anil Verma is the Chairman of the Board of Governors."
ROW = "Title,First Name,Last Name\nDr.,Anil & Meera,Verma"


@pytest.mark.parametrize("results,question,mode,kept,withheld", [
    # 'Meera' is only in the confidential list -> local, so the answer sees the row
    ([_txt("internal", WIKI, kw=1), _txt("internal", WIKI), _txt("confidential", ROW, **GOVERNORS)],
     "is Dr. Anil & Meera,Verma governer", "local_only", 3, 0),
    # every name the question asks about is in an ordinary source too -> withheld as before
    ([_txt("internal", WIKI, kw=1), _txt("internal", WIKI), _txt("confidential", ROW, **GOVERNORS)],
     "Is Dr. Anil Verma a governor?", "standard", 2, 1),
    # plural in the question, singular in the ordinary source: still found there -> withheld
    ([_txt("internal", "Each Governor serves two years.", kw=1), _txt("confidential", "Governors: Anil", **GOVERNORS)],
     "How many Governors are there?", "standard", 1, 1),
    # a glossary word ('Governors' -> governor/governer) is vocabulary, not a name, even if only the secret passage has it
    ([_txt("internal", "Opening hours are 9 to 5.", kw=1), _txt("confidential", "Governors: Anil", **OFFER)],
     "Who are the Governors?", "standard", 1, 1),
    # a lowercase ordinary word only the confidential source has isn't a name -> withheld
    ([_txt("internal", WIKI, kw=1), _txt("confidential", "salary band and payroll", **OFFER)],
     "what is the payroll for the chairman", "standard", 1, 1),
    # the organisation's name (in many titles) isn't a person's name
    ([_txt("internal", "Opening hours are 9 to 5.", kw=1), _txt("confidential", "Riverside receipts", **OFFER)],
     "When is Riverside open?", "standard", 1, 1),
])
def test_privacy_keeps_confidential_source_for_a_name_only_it_has(results, question, mode, kept, withheld):
    got_mode, got_results, got_withheld = answer.choose_privacy(results, {"confidential", "restricted"}, False,
                                                                question=question, synonyms=["governor", "governer"],
                                                                common={"riverside", "centre"})
    assert (got_mode, len(got_results), got_withheld) == (mode, kept, withheld)


def test_citations_and_rendering():
    assert answer.cited_numbers("Yes [2]. Also [1][2] and [9].", 3) == [2, 1]
    assert answer.render("Q: {{question}} S: {{sources}}", question="why", sources="[1] x") == "Q: why S: [1] x"
    text = answer.format_sources([{"title": "Bylaws", "section_path": ["Article 2"], "page_start": 3,
                                   "content": "Governors serve two years."}])
    assert text == "[1] Bylaws - Article 2, page 3\nGovernors serve two years."


def _rr(cls, score, kw=None):
    return {"classification": cls, "keyword_rank": kw, "rerank_score": score, "title": "Notes", "external_id": "n.docx"}


@pytest.mark.parametrize("results,mode", [
    ([_rr("confidential", 0.92), _rr("internal", 0.08, kw=1)], "local_only"),    # reranker beats a keyword fluke
    ([_rr("confidential", 0.30, kw=1), _rr("internal", 0.10)], "standard"),      # not relevant enough
    ([_rr("confidential", 0.90), _rr("internal", 0.85)], "standard"),           # ordinary answers just as well
    ([_rr("internal", 0.9), _rr("confidential", 0.95)], "standard"),            # not first: withheld
])
def test_privacy_routing_uses_rerank_scores(results, mode):
    assert answer.choose_privacy(results, {"confidential"}, False, question="q")[0] == mode

def test_local_adapt_applies_to_local_models_only(monkeypatch):
    """Change 0037: the value rule is added for Ollama models; cloud models get the prompt unchanged."""
    seen = {}

    def make(provider):
        def run(model, system, messages, temperature, max_tokens, timeout):
            seen[provider] = (system, messages[-1]["content"])
            if provider == "gemini":
                raise llm.LLMError("gemini HTTP 503")
            yield {"type": "delta", "text": "x"}
            yield {"type": "done", "usage": {"input": 1, "output": 1}}
        return run

    monkeypatch.setattr(llm, "PROVIDERS", {p: make(p) for p in ("gemini", "openrouter", "ollama")})
    monkeypatch.setattr(llm, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm, "OPENROUTER_API_KEY", "")       # not configured: falls through to the local model
    monkeypatch.setattr(llm, "_breaker", {})
    msgs = [{"role": "user", "content": "Sources...\n\nQuestion: q"}]
    out = llm.complete(CHAIN, "sys", msgs, local_adapt=answer.for_local)
    assert out["model"] == "ollama:local:3b"
    assert seen["gemini"] == ("sys", "Sources...\n\nQuestion: q")                 # cloud: unchanged
    system, user = seen["ollama"]
    assert system == "sys" + answer.LOCAL_SYSTEM and user.endswith(answer.LOCAL_REMINDER)
    assert user.startswith("Sources...\n\nQuestion: q")
    assert msgs[0]["content"] == "Sources...\n\nQuestion: q"                       # caller's list not changed


def test_for_local_keeps_earlier_messages():
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    system, out = answer.for_local("S", msgs)
    assert system.startswith("S ") and "never replaces the value" in system
    assert out[:2] == msgs[:2] and out[2]["content"] == "c" + answer.LOCAL_REMINDER


# --------------------------------------------------------------------------- change 0039

class _Stream:
    def __init__(self, sent):
        self.sent = sent
        self.status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_lines(self):
        yield '{"message": {"content": "Ok [1]."}, "done": false}'
        yield '{"done": true, "prompt_eval_count": 5, "eval_count": 2}'


class _Client:
    def __init__(self, sent):
        self.sent = sent

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def stream(self, method, url, json=None):
        self.sent.append(json)
        return _Stream(self.sent)


@pytest.mark.parametrize("thinks", [True, False])
def test_ollama_calls_set_the_context_and_turn_thinking_off(monkeypatch, thinks):
    sent = []
    monkeypatch.setattr(llm.httpx, "Client", lambda **kw: _Client(sent))
    monkeypatch.setattr(llm, "_raise_for_status", lambda resp, model: None)
    monkeypatch.setitem(llm._THINKS, "m:1b", thinks)
    events = list(llm._ollama(llm.Model("ollama", "m:1b"), "sys", [{"role": "user", "content": "q"}], 0.2, 100, 30))
    assert events[0] == {"type": "delta", "text": "Ok [1]."}
    assert sent[0]["options"]["num_ctx"] == llm.OLLAMA_NUM_CTX == 8192
    assert sent[0].get("think") is (False if thinks else None)    # only models with a thinking mode get it
