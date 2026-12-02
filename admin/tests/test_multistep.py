"""Multi-step questions (change 0006): planning, merging, and the answer pipeline using both."""
import pytest

from app import llm, multistep, search


@pytest.mark.parametrize("question, expected", [
    ("Compare the decisions of the April and June meetings", True),
    ("What changed between the 2024 and 2025 budgets?", True),
    ("Who chairs the committee that approved the budget?", True),
    ("What was decided in April and in June?", True),            # two months named
    ("When is the Harvest dinner?", False),
    ("How many governors are there?", False),
])
def test_only_questions_that_look_multi_part_are_planned(question, expected):
    assert multistep.needs_plan(question) is expected


def test_plan_reply_is_parsed_and_capped():
    q = "Compare April and June"
    assert multistep.parse_plan('```json\n{"sub_questions": ["April decisions", "June decisions"]}\n```', q) \
        == ["April decisions", "June decisions"]
    five = '{"sub_questions": ["a", "b", "c", "d", "e"]}'
    assert multistep.parse_plan(five, q) == ["a", "b", "c", "d"]
    assert multistep.parse_plan('{"sub_questions": ["only one"]}', q) == []            # one look-up is enough
    assert multistep.parse_plan('{"sub_questions": ["A", "a", "Compare April and June"]}', q) == []
    assert multistep.parse_plan("not json", q) == []


def test_simple_questions_never_call_the_planner(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **kw: pytest.fail("planner called for a simple question"))
    assert multistep.plan("When is the Harvest dinner?", [("gemini", "x")]) == []


def test_planner_failure_falls_back_to_one_search(monkeypatch):
    def broken(*a, **kw):
        raise llm.LLMError("all models failed")
    monkeypatch.setattr(llm, "complete", broken)
    assert multistep.plan("Compare April and June", [("gemini", "x")]) == []


def _rows(prefix, n):
    return [{"chunk_id": f"{prefix}{i}", "score": 1 / (i + 1)} for i in range(n)]


def test_merge_keeps_the_best_passages_of_every_sub_question():
    april, june = _rows("a", 8), _rows("j", 8)
    merged = multistep.merge([april, june], k=6)
    ids = [r["chunk_id"] for r in merged]
    assert ids[:4] == ["a0", "a1", "j0", "j1"] and len(ids) == 6
    assert {r["sub_question"] for r in merged} == {0, 1}
    shared = [{"chunk_id": "x", "score": 1}] + _rows("b", 3)
    merged = multistep.merge([shared, shared[:1] + _rows("c", 3)], k=8)
    assert [r["chunk_id"] for r in merged].count("x") == 1                             # no duplicates
    assert sum(r["chunk_id"].startswith("c") for r in merged) >= 2                     # the second still gets 2
    four = multistep.merge([_rows(p, 5) for p in "pqrs"], k=4)
    assert len(four) == 8 and all(sum(r["sub_question"] == i for r in four) == 2 for i in range(4))


def test_search_all_searches_each_sub_question(monkeypatch):
    calls = []

    def fake_search(kb_id, query, k=8, force_fallback=False):
        calls.append(query)
        return {"results": _rows(query[:1], 5), "notes": [f"note {query}"], "model": "m", "models_used": ["m"],
                "fallback_reason": None, "synonyms": [], "candidates": 5, "ms": 10}
    monkeypatch.setattr(search, "search", fake_search)
    found = multistep.search_all("kb", "Compare April and June", ["April decisions", "June decisions"], k=8)
    assert calls == ["Compare April and June", "April decisions", "June decisions"]   # the whole question too
    assert found["sub_questions"] == ["April decisions", "June decisions"]
    assert found["notes"][0].startswith("Split into 2 look-ups") and found["candidates"] == 15
    ids = [r["chunk_id"] for r in found["results"]]
    assert ids[:4] == ["C0", "C1", "C2", "C3"]                         # the whole question's best come first
    assert {r["sub_question"] for r in found["results"]} == {0, 1, 2}
