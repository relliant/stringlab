import json
from unittest.mock import Mock

import numpy as np
import pytest

from backend import train_phrase as train
from backend.app.domain.score import STANDARD, Note, Score
from backend.app.services import phrase, qwen
from backend.app.services import phrase_ranker as ranker


def note(beat, string, length=0.5, **kwargs):
    return Note(
        id=f"n{beat}".replace(".", "_"),
        pitch=64,
        start=beat,
        end=beat + length,
        beat=beat,
        length=length,
        string=string,
        fret=64 - STANDARD[string - 1],
        **kwargs,
    )


def coeff(name="changed", value=1.0):
    result = np.zeros(len(ranker.FEATURES))
    result[ranker.FEATURES.index(name)] = value
    return result


def test_model_contract_and_malformed_weights(tmp_path):
    path = tmp_path / "model.json"
    assert ranker.load(path) is None
    model = {"version": 1, "features": list(ranker.FEATURES), "weights": coeff().tolist()}
    path.write_text(json.dumps(model))
    np.testing.assert_array_equal(ranker.load(path), coeff())
    for fields in [
        {"version": True},
        {"version": 2},
        {"features": list(reversed(ranker.FEATURES))},
        {"weights": []},
        {"weights": None},
        *(
            {"weights": [v] * len(ranker.FEATURES)}
            for v in [True, "1", float("nan"), float("inf"), 1001, 10**400]
        ),
    ]:
        path.write_text(json.dumps(model | fields))
        assert ranker.load(path) is None
    for bad in [b"\xff", b"{", b"[]", b" " * 16385 + json.dumps(model).encode()]:
        path.write_bytes(bad)
        assert ranker.load(path) is None


def test_features_use_whole_chords_neighbors_and_not_timbre():
    ns = [note(4, 1), note(5, 3)]
    boundary = [note(3.5, 4, 1.5)]
    proposed = [note(4, 2), note(5, 3)]
    x = ranker.features(ns, proposed, boundary, boundary)
    values = dict(zip(ranker.FEATURES, x, strict=True))
    assert values["span"] == pytest.approx((14 - 5) / 4 / 2)
    assert values["changed"] == 0.5 and values["repluck_switch"] == 0.5
    assert values["boundary"] == pytest.approx((14 - 9.5) / 12)
    proposed[0].string_scores = [0, 0, 0, 0, 1, 0]
    np.testing.assert_array_equal(x, ranker.features(ns, proposed, boundary, boundary))


def test_pairwise_training_matches_inference_and_ignores_unmatched_notes(tmp_path):
    ns = [note(0, 2), note(1, 1)]
    row = train.example(ns, [], [], [ns, [note(0, 1), note(1, 2)]], {"n0": (1, 0)})
    assert row[1].tolist() == [0, 1] and row[2] == 1
    with pytest.raises(ValueError):
        train.pairs([(row[0], np.ones(2), 2)])
    path = tmp_path / ranker.NAME
    train.train([row], [row], path)
    weights = ranker.load(path)
    assert train.metrics([row], weights) == {
        "windows": 1,
        "matched": 1,
        "first": 0,
        "ranked": 1,
        "ceiling": 1,
    }
    with pytest.raises(FileExistsError):
        train.train([row], [row], path)


@pytest.mark.parametrize("choice,status", [("p1", "qwen"), ("p3", "local")])
def test_only_review_top_three_and_current_never_discard_editor_choices(monkeypatch, choice, status):
    score = Score(duration=4, notes=[note(0, 1)])

    # All five plans are physically valid. Penalize staying on the original
    # string here so the unchanged plan is guaranteed to fall outside top 3.
    def plans(*args):
        for string in range(1, 6):
            yield str(string), [note(0, string)]

    monkeypatch.setattr(phrase, "_alternatives", plans)
    monkeypatch.setattr(ranker, "load", lambda: coeff())
    response = Mock(return_value=qwen.PhraseChoice(plan=choice, reason="整句较连贯"))
    monkeypatch.setattr(qwen, "_structured", response)
    before = score.model_dump_json()
    result = phrase.advise(score, qwen.Request(note_id="n0", goal="original"))
    payload = response.call_args.args[0]
    assert set(payload["plans"]) == set(payload["evidence"]) == {"p0", "p1", "p2", "p4"}
    assert payload["plans"]["p4"] == [(1, 0)] and result["options"][4]["changes"] == []
    assert result["review_count"] == 4 and result["local_ranked"]
    assert [p["changes"][0]["string"] for p in result["options"][:-1]] == [2, 3, 4, 5]
    assert result["source"] == status and result["selected"] == ("p1" if status == "qwen" else "p0")
    if status == "local":
        assert result["status"] == "invalid_response"
    assert before == score.model_dump_json()


@pytest.mark.parametrize(
    "goal,capo,drop",
    [("easy", 0, False), ("comfort", 0, False), ("original", 1, False), ("original", 0, True)],
)
def test_other_goals_and_tunings_preserve_previous_order(monkeypatch, goal, capo, drop):
    tuning = STANDARD.copy()
    if drop:
        tuning[-1] -= 2
    score = Score(
        duration=4, capo=capo, tuning=tuning, notes=[note(0, 3).model_copy(update={"fret": 9 - capo})]
    )
    load = Mock(side_effect=AssertionError("unexpected model load"))
    monkeypatch.setattr(ranker, "load", load)
    remote = Mock(side_effect=qwen.Unavailable("offline"))
    monkeypatch.setattr(qwen, "rank_phrase", remote)
    result = phrase.advise(score, qwen.Request(note_id="n0", goal=goal))
    assert "local_ranked" not in result and len(result["options"]) == len(
        remote.call_args.args[0]["plans"]
    )
    load.assert_not_called()


def test_fixed_boundaries_and_stable_local_fallback(monkeypatch):
    score = Score(
        duration=15,
        notes=[
            note(3, 1, 2),
            note(4, 3),
            note(5, 2, locked=True),
            note(6, 2, source="manual"),
            note(7, 3, source="vision", visual_evidence="tip"),
            note(11, 2, 2),
            note(12, 1),
        ],
    )
    before = score.model_dump_json()
    monkeypatch.setattr(qwen, "rank_phrase", Mock(side_effect=qwen.Unavailable("offline")))
    req = qwen.Request(note_id="n4", goal="original")
    monkeypatch.setattr(ranker, "load", lambda: None)
    fallback = phrase.advise(score, req)
    monkeypatch.setattr(ranker, "load", lambda: coeff(value=0))
    result = phrase.advise(score, req)
    assert result["options"] == fallback["options"] and result["local_ranked"]
    assert result["source"] == "local" and result["message"] == "offline"
    for option in result["options"]:
        assert all(c["note_id"] in {"n4", "n11"} and c["string"] != 1 for c in option["changes"])
    assert score.model_dump_json() == before
    remote = Mock(side_effect=AssertionError("single option"))
    monkeypatch.setattr(qwen, "rank_phrase", remote)
    for n in score.notes:
        n.locked = True
    assert phrase.advise(score, req)["status"] == "single_plan"
    remote.assert_not_called()
