import json
from unittest.mock import Mock

import httpx
import pytest

from backend import benchmark_qwen as bench
from backend.app.domain.score import Note, Score
from backend.app.services import phrase, qwen


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(qwen, "ENV_FILE", tmp_path / "missing.env")
    for name in ("QWEN_BASE_URL", "QWEN_MODEL", "QWEN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(httpx.Client, "send", Mock(side_effect=AssertionError("network forbidden")))


def note(name, beat, string=1):
    return Note(
        id=name,
        pitch=64,
        start=beat,
        end=beat + 0.5,
        beat=beat,
        length=0.5,
        string=string,
        fret={1: 0, 2: 5}[string],
    )


def setup_recording(tmp_path, monkeypatch):
    (tmp_path / "00_demo_mic.wav").touch()
    (tmp_path / "00_demo.jams").touch()
    score = Score(duration=20, bpm=60, notes=[note("a", 0), note("b", 1), note("c", 9)])
    truth = Score(duration=20, bpm=60, notes=[note("x", 0, 2), note("y", 1), note("z", 9)])
    monkeypatch.setattr(bench, "guitarset_truth", lambda _: truth)
    monkeypatch.setattr(bench, "analyze", lambda *a, **kw: score)
    return score


def test_compact_phrase_only_sends_musical_evidence(monkeypatch):
    notes = [note(f"private-{i}", i / 2, 2) for i in range(12)]
    for n in notes:
        n.string_scores = [0.25, 0.65, 0.1, 0, 0, 0]
    notes[0].locked = True
    score = Score(title="private-project", duration=10, notes=notes)

    def candidate(score, notes, boundary, style):
        if style != "easy":
            return notes
        return [
            n.model_copy(update={"string": 1, "fret": 0}) if i == 3 else n for i, n in enumerate(notes)
        ]

    monkeypatch.setattr(phrase, "_candidate", candidate)
    call = Mock(return_value={"choices": [{"message": {"content": '{"plan":"p1","reason":"空弦"}'}}]})
    monkeypatch.setattr(qwen, "call", call)
    result = phrase.advise(score, qwen.Request(note_id=notes[3].id, goal="original"))
    assert result["source"] == "qwen" and result["notes"] == 12
    assert result["options"][1]["changes"] == [{"note_id": "private-3", "string": 1, "fret": 0}]
    body = call.call_args.args[1]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] <= 160 and body["temperature"] == 0
    text = body["messages"][1]["content"]
    assert "private" not in text and ": " not in text
    data = json.loads(text)
    assert len(data["notes"]) == 2 and data["plans"]["p1"] == [[2, 5], [1, 0]]
    assert data["tonePct"] == {"1": [25, 65, 10, 0, 0, 0]}
    assert data["evidence"]["p1"]["switch"] == 2 and data["evidence"]["p0"]["tone"] == 65


def test_chord_spans_include_sustained_boundary_and_exclude_open_strings():
    prior = note("old", 0, 2).model_copy(update={"length": 1.5})
    current = note("new", 1).model_copy(update={"pitch": 62, "string": 3, "fret": 7})
    stats = phrase._evidence([current, note("open", 1)], [prior], 0)
    assert stats["span"] == 2 and stats["shapes"] == ["x-x-x-7-5-0"]
    assert stats["jumps"] == 0 and stats["open"] == 1
    assert phrase._evidence([current], [prior], 5)["reach"] < stats["reach"]


@pytest.mark.parametrize("status", [400, 422, 401, 403, 500])
def test_chat_retries_only_for_unsupported_options(monkeypatch, status):
    bodies = []

    def send(client, request, **kwargs):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            status if len(bodies) == 1 else 200, json={"choices": []}, request=request
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    config = qwen._Config("https://example.invalid", "test", "hidden")
    if status in (400, 422):
        assert qwen._chat(config, []) == {"choices": []}
        assert len(bodies) == 2 and "chat_template_kwargs" not in bodies[1]
    else:
        with pytest.raises(qwen.Unavailable):
            qwen._chat(config, [])
        assert len(bodies) == 1


def test_benchmark_filters_recordings_and_preserves_audio_baseline(tmp_path, monkeypatch):
    score = setup_recording(tmp_path, monkeypatch)
    analyze = Mock(return_value=score)
    monkeypatch.setattr(bench, "analyze", analyze)
    monkeypatch.setattr(
        phrase, "advise", Mock(return_value={"source": "local", "status": "single_plan"})
    )
    result = bench.benchmark(tmp_path, names=["00_demo"], per_recording=1, baseline_audio=True)
    assert result["windows"] == 1 and not analyze.call_args.kwargs["polyphonic_model"]
    with pytest.raises(ValueError):
        bench.benchmark(tmp_path, names=["missing"])


def test_comparison_uses_complete_plans_and_success_only(tmp_path, monkeypatch):
    setup_recording(tmp_path, monkeypatch)

    def advise(score, req):
        assert req.goal == "original"
        if req.note_id == "c":
            return {"source": "local", "status": "timeout"}
        return {
            "source": "qwen",
            "selected": "p1",
            "options": [
                {"id": "p0", "changes": []},
                {
                    "id": "p1",
                    "changes": [
                        {"note_id": "a", "string": 2, "fret": 5},
                        {"note_id": "b", "string": 2, "fret": 5},
                    ],
                },
            ],
        }

    monkeypatch.setattr(phrase, "advise", advise)
    result = bench.benchmark(tmp_path, limit=3)
    assert result["statuses"] == {"success": 1, "timeout": 1}
    c = result["comparison"]
    assert (c["matched_notes"], c["local_correct"], c["qwen_correct"]) == (2, 1, 1)
    assert (c["improved"], c["worsened"], c["candidate_ceiling_correct"]) == (1, 1, 1)
    assert result["latency_windows"] == 2
    assert result["success_rate"] == 0.5 and result["mean_success_seconds"] is not None


def test_auth_stops_and_single_plan_never_counts_as_qwen(tmp_path, monkeypatch):
    setup_recording(tmp_path, monkeypatch)
    advise = Mock(side_effect=[{"source": "local", "status": "auth_failed"}, AssertionError()])
    monkeypatch.setattr(phrase, "advise", advise)
    report = bench.benchmark(tmp_path, limit=5)
    assert report["stopped_on_auth_failure"] and report["windows"] == 1
    assert report["comparison"]["qwen_accuracy"] is None
    assert report["mean_success_seconds"] is None and report["success_rate"] == 0
    assert advise.call_count == 1
    advise.side_effect = None
    advise.return_value = {"source": "local", "status": "single_plan"}
    report = bench.benchmark(tmp_path, limit=1)
    assert report["statuses"] == {"single_plan": 1}
    assert report["mean_latency_seconds"] is None


def test_one_to_one_matching_and_nonoverlapping_windows():
    score = Score(duration=20, notes=[note("a", 0), note("b", 0.01), note("c", 9)])
    truth = Score(duration=20, notes=[note("x", 0), note("z", 9)])
    matched = bench.matched_notes(truth, score)
    assert set(matched) == {"a", "c"}
    assert [[n.id for n in notes] for _, notes in bench.windows(score, matched)] == [["a", "b"], ["c"]]


@pytest.mark.parametrize(
    "status,message",
    [
        ("auth_failed", "认证失败"),
        ("timeout", "超时"),
        ("invalid_response", "无效"),
        ("service_error", "服务"),
    ],
)
def test_doctor_reports_safe_error(monkeypatch, status, message):
    monkeypatch.setattr(qwen, "_config", lambda: qwen._Config("https://invalid", "model", "secret"))
    monkeypatch.setattr(qwen, "call", Mock(side_effect=qwen.Unavailable("secret", status)))
    result = qwen.diagnose()
    assert result["error_status"] == status and message in result["error"]
    assert "secret" not in json.dumps(result, ensure_ascii=False)


def test_http_failure_classification(monkeypatch):
    config = qwen._Config("https://invalid", "model", "secret")
    for response, expected in [
        (httpx.Response(401), "auth_failed"),
        (httpx.ReadTimeout("secret"), "timeout"),
        (httpx.Response(200, content=b"bad"), "invalid_response"),
    ]:

        def send(client, request, response=response, **kwargs):
            if isinstance(response, Exception):
                raise response
            response.request = request
            return response

        monkeypatch.setattr(httpx.Client, "send", send)
        with pytest.raises(qwen.Unavailable) as error:
            qwen.call("models", config=config)
        assert error.value.status == expected
        assert "secret" not in str(error.value)


def test_phrase_propagates_invalid_and_single_plan(monkeypatch):
    score = Score(duration=4, notes=[note("a", 0)])
    monkeypatch.setattr(
        qwen, "rank_phrase", Mock(side_effect=qwen.Unavailable("bad", "invalid_response"))
    )
    result = phrase.advise(score, qwen.Request(note_id="a"))
    assert result["source"] == "local" and result["status"] == "invalid_response"
    score.notes[0].locked = True
    assert phrase.advise(score, qwen.Request(note_id="a"))["status"] == "single_plan"
