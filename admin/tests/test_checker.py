"""Answer checking (change 0009): claim sentences scored against the passages they cite."""
import pytest

from app import checker, evals, guard

SOURCES = [{"content": "The dinner is on 1 November at 6 pm. Tickets cost 15 dollars."},
           {"content": "Parking is in the north lot."},
           {"content": "Volunteers meet on Saturdays."}]


def test_claim_sentences_are_split_and_labels_skipped():
    answer = ("## Dinner\n\nThe dinner is on 1 November [1]. Tickets cost 15 dollars per person [1].\n"
              "- Parking is in the north lot [2].\nDetails:\nOk.\n"
              "I couldn't find anything about the menu in the documents.")
    assert checker.sentences(answer) == ["The dinner is on 1 November [1].", "Tickets cost 15 dollars per person [1].",
                                         "Parking is in the north lot [2]."]


def test_a_sentence_is_judged_against_what_it_cites():
    assert checker.pairs_for("Parking is north [2].", SOURCES) == ["Parking is in the north lot."]
    assert len(checker.pairs_for("No citation here at all.", SOURCES)) == 3          # uncited: first three
    assert checker.pairs_for("Bad number [9].", SOURCES)[0].startswith("The dinner")


def test_long_passages_are_judged_in_short_windows():
    passage = " ".join(f"Sentence number {i} says something about the hall." for i in range(40))
    wins = checker.windows(passage)
    single = [w for w in wins if len(w) <= checker.WINDOW_CHARS]
    assert len(single) > 1 and len(wins) == 2 * len(single) - 1          # windows plus neighbouring pairs
    assert all(f"Sentence number {i} " in " ".join(single) for i in range(40))   # nothing dropped
    assert checker.pairs_for("About the hall [1].", [{"content": passage}]) == wins
    assert checker.windows("") == []


def test_thresholds_match_the_calibration():
    assert checker.verdict(0.45) == "supported"
    assert checker.verdict(0.32) == "partly"
    assert checker.verdict(0.2) == "unsupported"        # what unrelated sources typically score


def test_support_is_the_share_of_supported_sentences(monkeypatch):
    seen = []

    def fake(pairs, timeout=20):
        seen.extend(pairs)
        return [{"entailment": 0.9 if "15 dollars" in p["hypothesis"] else
                 0.35 if "north" in p["hypothesis"] else 0.05} for p in pairs]
    monkeypatch.setattr(guard, "nli_scores", fake)
    result = checker.check("Tickets cost 15 dollars per person [1]. Parking is in the north lot [2]. "
                           "The dinner is free for everyone [1].", SOURCES)
    assert [s["status"] for s in result["sentences"]] == ["supported", "partly", "unsupported"]
    assert result["support"] == pytest.approx(0.5) and result["unsupported"] == ["The dinner is free for everyone [1]."]
    assert all("[" not in p["hypothesis"] for p in seen)                              # citation marks stripped


def test_unavailable_checker_leaves_the_answer_unchecked(monkeypatch):
    def down(*a, **kw):
        raise guard.GuardUnavailable("loading")
    monkeypatch.setattr(guard, "nli_scores", down)
    assert checker.check("Tickets cost 15 dollars per person [1].", SOURCES) is None
    assert checker.check("Tickets cost 15 dollars per person [1].", []) is None


def test_eval_runs_report_how_grounded_answers_are():
    m, _ = evals.score_case({"question": "q"}, {"answer": "x", "check": {"support": 0.75}}, [], [])
    assert m["grounded"] == 0.75
    s = evals.summarise([{"metrics": {"grounded": 1.0}, "passed": True, "category": None},
                         {"metrics": {"grounded": 0.5}, "passed": True, "category": None}])
    assert s["grounded"] == 0.75


# --------------------------------------------------------------------------- change 0029

def guard_ready() -> bool:
    try:
        guard.nli_scores([{"premise": "The hall is open.", "hypothesis": "The hall is open."}], timeout=30)
        return True
    except Exception:
        return False


EVENT_PAGE = ("Lantern Evening\nMar 03, 2027 – Apr 30, 2027\n7:00 PM - 9:00 PM\nCommunity hall, all welcome. "
              "Bring a lantern and a dish to share; volunteers set up from 5 PM.")


def test_openers_are_removed_before_checking():
    assert checker.claim("Based on the provided sources, the hall opens at 9 [1].") == "The hall opens at 9."
    assert checker.claim("According to the documents, dues are $20.") == "Dues are $20."
    assert checker.claim("The sources say that dues are $20 [2].") == "Dues are $20."
    assert checker.claim("Dues, based on the provided sources, are $20.") == "Dues, based on the provided sources, are $20."


def test_dates_are_written_the_same_way():
    assert checker.normalise("Mar 03, 2027 – Apr 30, 2027") == "March 3, 2027 to April 30, 2027"
    assert checker.normalise("from November 07, 2027, to January 31, 2028") == "from November 7, 2027, to January 31, 2028"
    assert checker.normalise("Sept. 5 and 06 Jan 2027") == "September 5 and 6 January 2027"
    assert checker.normalise("Mayor of the town") == "Mayor of the town"          # words that start like months
    assert checker.normalise("pages 10-12") == "pages 10-12"                    # only dashes between dates


@pytest.mark.skipif(not guard_ready(), reason="the guard's NLI model isn't available")
def test_a_reworded_event_date_is_supported_and_a_wrong_one_is_not():
    ok = checker.check("Based on the provided sources, Lantern Evening is scheduled from March 3, 2027, to "
                       "April 30, 2027 [1].", [{"content": EVENT_PAGE}])
    assert ok and ok["sentences"][0]["status"] == "supported", ok
    wrong = checker.check("Lantern Evening is scheduled from June 3, 2027, to July 30, 2027 [1].",
                          [{"content": EVENT_PAGE}])
    assert wrong and wrong["sentences"][0]["status"] != "supported", wrong


def test_answers_are_asked_to_skip_openers_and_keep_source_dates():
    from app import answer
    assert "Based on the provided sources" in answer.SYSTEM and "as the sources write them" in answer.SYSTEM
