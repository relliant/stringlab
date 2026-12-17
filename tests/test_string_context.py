from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from backend.app.domain.score import Note, Score
from backend.app.pipeline import fretting, string_context, timbre
from backend.app.services import phrase, qwen


def note(i, pitch=64, **fields):
    return Note(id=f"n{i}", start=i * 0.2, end=i * 0.2 + 0.15, beat=i, length=1, pitch=pitch, **fields)


def vector(n):
    x = np.zeros(85, dtype=np.float32)
    x[0] = n.pitch
    return x


def test_chord_sort_and_context_obey_playable_strings():
    chord = [note(0), note(1, 40).model_copy(update={"start": 0.02}), note(2, 88)]
    ordered, x = string_context.features([(n, vector(n)) for n in chord])
    assert [n.pitch for n in ordered] == [40, 64, 88]
    assert x.shape == (3, string_context.WIDTH)
    assert list(x[:, 0]) == [40, 64, 88]
    model = Mock()
    model.run.return_value = [np.zeros((1, 3, 6), np.float32)]
    scores = string_context.predict(model, x)
    np.testing.assert_allclose(scores.sum(1), 1)
    assert scores[0, 5] == scores[2, 0] == 1 and np.count_nonzero(scores[1]) == 6


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros((1, 4, 6), np.float64),
        np.zeros((1, 3, 6), np.float32),
        np.full((1, 4, 6), np.nan, np.float32),
    ],
)
def test_context_rejects_invalid_output(bad):
    model = Mock()
    model.run.return_value = [bad]
    with pytest.raises(ValueError):
        string_context.predict(model, np.zeros((4, string_context.WIDTH), np.float32))


def test_missing_or_damaged_context_is_optional(tmp_path):
    path = tmp_path / "model.onnx"
    assert string_context.load(path) is None
    for data in [b"", b"wrong", bytes(2**20 + 1)]:
        path.write_bytes(data)
        assert string_context.load(path) is None


def test_context_overlaps_batches_and_preserves_single_note_fallback(monkeypatch):
    notes = [note(i) for i in range(530)]
    score = Score(duration=107, notes=notes)
    monkeypatch.setattr(timbre, "load", lambda: object())
    monkeypatch.setattr(timbre, "extract", lambda path, ns: ((n, vector(n)) for n in ns))
    monkeypatch.setattr(timbre, "predict", lambda x, m: np.tile([1, 0, 0, 0, 0, 0], (len(x), 1)))
    monkeypatch.setattr(string_context, "load", lambda: object())
    windows = []

    def contextual(model, x):
        windows.append(len(x))
        if len(windows) == 2:
            raise RuntimeError("bad graph")
        return np.tile([0, 1, 0, 0, 0, 0], (len(x), 1))

    monkeypatch.setattr(string_context, "predict", contextual)
    timbre.score_strings(score, Path("unused"))
    assert windows == [268, 280]
    assert notes[255].string_scores[1] == 0.85
    assert all(n.string_scores[0] == 1 for n in notes[256:])
    assert len(score.warnings) == 1 and "上下文" in score.warnings[0]


def test_simultaneous_order_does_not_change_voicing_and_anchors_reserve_future():
    manual = note(2, source="manual", string=1, fret=0)
    video = note(3, source="vision", visual_evidence="tip", string=2, fret=5)
    sustained = note(0).model_copy(update={"length": 4})
    chord = [
        note(i, p).model_copy(update={"start": 0, "beat": 0}) for i, p in enumerate([40, 50, 55], 4)
    ]
    a = Score(duration=3, notes=[manual, video, sustained, *chord])
    b = a.model_copy(deep=True)
    b.notes.reverse()
    before = [n.model_dump() for n in (manual, video)]
    for s in (a, b):
        fretting.assign(s)
        assert all(n.string for n in s.notes)
        Score.model_validate_json(s.model_dump_json())
    assert [n.model_dump() for n in (manual, video)] == before
    assert sustained.string not in (1, 2)
    assert {n.id: n.string for n in a.notes} == {n.id: n.string for n in b.notes}


def test_reset_hand_after_rest_but_retain_fast_same_string():
    first = note(0, string=3, fret=9, locked=True)
    repeat = note(1)
    later = note(12)
    s = Score(duration=4, notes=[first, repeat, later])
    fretting.assign(s)
    assert repeat.string == 3 and later.string == 1


def test_quantitative_claims_are_recomputed_from_local_choices(monkeypatch):
    s = Score(duration=2, notes=[note(i, 64 + i, string=1, fret=i) for i in range(4)])
    req = qwen.Request(note_id="n1", goal="original")
    monkeypatch.setattr(
        qwen, "rank", lambda _: qwen.Choice(position="p0", chord=None, reason="三弦空弦")
    )
    result = qwen.advise(s, req)
    assert result["source"] == "qwen" and "1 弦 1 品" in result["reason"]
    monkeypatch.setattr(qwen, "rank_phrase", lambda _: qwen.PhraseChoice(plan="p0", reason="全空弦"))
    result = phrase.advise(s, req)
    assert result["source"] == "qwen" and "1 个空弦" in result["reason"]
    assert "全空弦" not in result["reason"]


def test_high_position_is_a_complete_alternative_without_side_effects(monkeypatch):
    s = Score(duration=2, notes=[note(i, 64 + i, string=1, fret=i) for i in range(4)])
    before = s.model_dump_json()
    monkeypatch.setattr(
        qwen, "rank_phrase", Mock(side_effect=qwen.Unavailable("off", "not_configured"))
    )
    response = phrase.advise(s, qwen.Request(note_id="n0", goal="original"))
    assert s.model_dump_json() == before
    high = next(p for p in response["options"] if p["label"] == "高把位")
    assert len(high["changes"]) == 4
    assert all(change["fret"] >= 8 for change in high["changes"])
