"""Change 0038: five answer-quality fixes from a review. Long sections are read around the passage that matched,
table rows and listed items are checked as whole claims, each part of a split question can keep the answer local,
and a cached answer keeps its check and flags (the reranker's windows are tested in guard/test_guard.py)."""
from app import answer, checker, search

SECTION = " ".join(f"Rule {i}: riders sign the logbook before taking bike {i} out." for i in range(80))
CHILD = "Rule 71: riders sign the logbook before taking bike 71 out."


def test_a_long_section_is_cut_around_the_passage_that_matched():
    r = {"content": SECTION, "matched_child": CHILD}
    assert len(SECTION) > answer.SOURCE_CHARS and SECTION.find(CHILD) > answer.SOURCE_CHARS
    body = search.passage_window(r, answer.SOURCE_CHARS)
    assert CHILD in body and body.startswith("…") and len(body) <= answer.SOURCE_CHARS + 2
    assert CHILD in answer.format_sources([{**r, "title": "Workshop rules"}])
    assert search.passage_window({"content": SECTION}, 100) == SECTION[:100]             # no child: the start
    early = {"content": SECTION, "matched_child": SECTION[:60]}
    assert search.passage_window(early, 500) == SECTION[:500]                          # child already in the start
    lost = {"content": SECTION, "matched_child": "A passage the section no longer holds."}
    assert search.passage_window(lost, 500).startswith("A passage the section no longer holds.")


def test_the_checker_reads_the_matched_passage_of_a_long_section():
    premises = checker.pairs_for("Riders sign the logbook [1].", [{"content": SECTION, "matched_child": CHILD}])
    assert any(CHILD in p for p in premises)


TABLE_ANSWER = """The club's roles are:

| Role | Term | Seats |
|---|---|---|
| Ride leader | 2 years [1] | 11 [1] |
| Treasurer | 3 years [2] | 1 [2] |

The Workshop Committee is responsible for:

- Servicing the club bikes every month [1]
- Ordering spare parts [2]

Details:
- Ask at the front desk."""


def test_table_rows_are_checked_as_header_value_claims():
    found = checker.claims(TABLE_ANSWER)
    judged = [j for _, j in found]
    assert "Role: Ride leader; Term: 2 years [1]; Seats: 11 [1]" in judged
    assert ("Ride leader | 2 years [1] | 11 [1]", "Role: Ride leader; Term: 2 years [1]; Seats: 11 [1]") in found
    assert not any(j.startswith("Role: Role") or "---" in j for j in judged)          # header and rule are no claims
    # listed items are judged on their own: adding the lead-in lowered the scores on the eval set
    assert ("Servicing the club bikes every month [1]",) * 2 in found
    assert "Ask at the front desk." in judged and not any(j.endswith(":") for j in judged)
    assert checker.sentences(TABLE_ANSWER) == [s for s, _ in found]


def _r(cid, cls, score):
    return {"chunk_id": cid, "classification": cls, "rerank_score": score, "keyword_rank": None,
            "title": "Notes", "external_id": "n.md"}


def test_a_confidential_passage_first_for_its_part_keeps_the_answer_local():
    whole = [_r("a", "internal", 0.9), _r("b", "internal", 0.7), _r("s", "confidential", 0.85)]
    salary_part = [_r("s", "confidential", 0.85), _r("c", "internal", 0.1)]
    leave_part = [_r("a", "internal", 0.9)]
    mode, kept, withheld = answer.choose_privacy(whole, {"confidential"}, False, parts=[leave_part, salary_part])
    assert mode == "local_only" and withheld == 0
    # the part's ordinary passage scores about as well: the confidential one isn't clearly what it is about
    close = [_r("s", "confidential", 0.85), _r("c", "internal", 0.8)]
    assert answer.choose_privacy(whole, {"confidential"}, False, parts=[leave_part, close])[0] == "standard"
    # not relevant enough on its own
    weak = [_r("s", "confidential", 0.2), _r("c", "internal", 0.01)]
    assert answer.choose_privacy(whole, {"confidential"}, False, parts=[weak])[0] == "standard"
    # a passage that didn't make it into the sources can't move the answer
    gone = [_r("z", "confidential", 0.95)]
    assert answer.choose_privacy(whole, {"confidential"}, False, parts=[gone])[0] == "standard"
    # a single question: unchanged
    assert answer.choose_privacy(whole, {"confidential"}, False)[0] == "standard"
