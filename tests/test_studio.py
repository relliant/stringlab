import json
from io import BytesIO
from unittest.mock import Mock, patch

import httpx
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app import store, worker
from backend.app.demo import study
from backend.app.domain.score import Chord, Note, Score
from backend.app.main import app
from backend.app.services import phrase, qwen


@pytest.fixture(autouse=True)
def isolated_qwen(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen, "ENV_FILE", tmp_path / ".env")
    for key in ("QWEN_API_KEY", "QWEN_MODEL", "QWEN_BASE_URL"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    store.setup()
    # Synchronously drive the very same job function, without spawning a supervisor.
    return TestClient(app)


def run(pid):
    with store.db(True) as conn:
        state = store.fetch(conn, pid)
        store.update(conn, pid, status="running")
    worker.process(pid, state["run"])


def test_lifecycle(client):
    file = study(2)
    res = client.post(
        "/api/projects", data={"options": '{"bpm":96,"offset":0}'}, files={"file": ("练习.wav", file)}
    )
    assert res.status_code == 201
    pid = res.json()["id"]
    base = "/api/projects/" + pid
    run(pid)
    first = client.get(base).json()
    assert first["rev"] == 1 and first["score"]["notes"] and first["score"]["beats"][0] == 0
    assert client.get(base + "/media/original.m4a", headers={"range": "bytes=0-20"}).status_code == 206
    assert client.get(base + "/media/source").status_code == 404
    changed = first["score"]
    n = next(v for v in changed["notes"] if v["string"])
    n.update(locked=True, technique="slide", source="manual")
    assert client.put(base + "/score?base=1", json=changed).json() == {"rev": 2}
    assert client.put(base + "/score?base=1", json=changed).status_code == 409
    assert client.get(base + "?rev=1").json()["score"]["notes"][0]["locked"] is False
    assert client.post(base + "/advice?base=2", json={"note_id": n["id"]}).json()["source"] == "local"
    for fmt in ("gp5", "mid", "pdf", "txt", "json", "musicxml"):
        response = client.get(base + "/export/" + fmt)
        assert response.status_code == 200 and len(response.content) > 30
    assert client.post(base + "/retry", json={"bpm": 96, "offset": 0, "section": [0, 2]}).is_success
    run(pid)
    assert client.get(base).json()["rev"] == 2
    assert client.get(base).json()["pending"] == 3
    candidate = client.get(base + "?rev=3").json()["score"]
    assert next(a for a in candidate["notes"] if a["id"] == n["id"])["technique"] == "slide"
    assert client.post(base + "/restore/3?base=2").json()["rev"] == 4
    assert client.post(base + "/retry", json={}).is_success
    assert client.post(base + "/cancel").json()["status"] == "cancelled"
    assert client.get(base).json()["score"]


def test_reject_invalid_input_and_mismatched_origin(client):
    assert client.post("/api/projects", files={"file": ("test.wav", b"unreadable")}).status_code == 422
    assert client.get("/api/projects").json() == []
    assert client.post("/api/doctor", headers={"origin": "http://external.invalid"}).status_code == 403
    assert client.post("/api/doctor").json()["configured"] is False
    assert client.get("/api/projects/missing").status_code == 404


def test_qwen_legal_candidate_only(monkeypatch):
    s = Score(
        title="not sent",
        duration=4,
        notes=[
            Note(id="a", pitch=64, beat=0, length=1, start=0, end=1, string=2, fret=5),
            Note(id="b", pitch=65, beat=0, length=1, start=0, end=1, string=1, fret=1, locked=True),
        ],
    )
    req = qwen.Request(note_id="a")
    original = s.model_dump_json()
    for content, source in [
        ("not json", "local"),
        ('{"position":"p77","reason":"wrong"}', "local"),
        ('{"position":"p0","reason":"就近"}', "qwen"),
    ]:
        with patch.object(
            qwen, "call", return_value={"choices": [{"message": {"content": content}}]}
        ) as call:
            result = qwen.advise(s, req)
            assert result["source"] == source and result["position"]["string"] != 1
            assert "not sent" not in json.dumps(call.call_args.args)
    for key in ["QWEN_MODEL", "QWEN_API_KEY", "QWEN_BASE_URL"]:
        monkeypatch.setenv(key, "http://local.invalid")
    with patch.object(httpx.Client, "post", return_value=httpx.Response(401)):
        assert "认证失败" in qwen.advise(s, req)["message"]
    with patch.object(httpx.Client, "post", side_effect=httpx.ReadTimeout("offline")):
        assert qwen.advise(s, req)["source"] == "local"
    assert original == s.model_dump_json()


def test_qwen_refresh_and_process_override(client, monkeypatch):
    def save(key):
        qwen.ENV_FILE.write_text(
            f"QWEN_BASE_URL=https://local.invalid/v1\nQWEN_MODEL=demo\nQWEN_API_KEY={key}\n"
        )

    assert not client.get("/api/status").json()["qwen"]
    save("first")
    assert client.get("/api/status").json()["qwen"]
    seen = []

    def respond(session, request, **kwargs):
        seen.append(request.headers["authorization"])
        save("second")
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "demo"}]}, request=request)
        body = json.loads(request.content)
        assert body["model"] == "demo"
        content = '{"position":"p0","reason":"空弦"}'
        if '"plans"' in body["messages"][-1]["content"]:
            content = '{"plan":"p0","reason":"空弦衔接"}'
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}, request=request
        )

    monkeypatch.setattr(httpx.Client, "send", respond)
    assert qwen.diagnose() == {
        "configured": True,
        "model": True,
        "chat": True,
        "json": True,
        "phrase": True,
    }
    assert seen == ["Bearer first"] * 4
    assert qwen.diagnose()["json"] and seen[-1] == "Bearer second"
    monkeypatch.setenv("QWEN_API_KEY", "override")
    assert qwen.diagnose()["json"] and seen[-1] == "Bearer override"
    monkeypatch.delenv("QWEN_API_KEY")
    save("")
    assert not qwen.configured()


def test_example_audio():
    assert sf.info(BytesIO(study(2))).duration == 5


def event(name, beat, string, length=1, **kwargs):
    return Note(
        id=name,
        pitch=64,
        start=beat,
        end=beat + length,
        beat=beat,
        length=length,
        string=string,
        fret={None: None, 1: 0, 2: 5, 3: 9, 4: 14}[string],
        **kwargs,
    )


def test_partial_analysis_applies_vision_after_merge_and_preserves_edits(client, monkeypatch):
    from backend.app.pipeline import transcribe, vision

    pid = client.post("/api/projects", files={"file": ("demo.wav", study(2))}).json()["id"]
    score = Score(
        duration=5,
        bpm=60,
        notes=[event("outside", 0, 1), event("manual", 1, 1, source="manual"), event("old", 2, 1)],
    )
    with store.db(True) as conn:
        store.record(conn, pid, score, "analysis")
        store.update(conn, pid, status="ready", video=1, rev=1)
    endpoint = f"/api/projects/{pid}"
    options = {"section": [1, 3], "corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "string_model": False}
    assert client.post(endpoint + "/retry", json=options).is_success
    monkeypatch.setattr(worker.media, "unpack", lambda *_: (None, None))

    def fresh(*args, **kwargs):
        assert kwargs["string_model"] is False
        return Score(duration=5, notes=[event("duplicate", 1, 2), event("new", 2, 1)])

    def support(merged, *args, section):
        assert section == (1, 3) and [n.id for n in merged.notes] == ["outside", "manual", "new"]
        return vision._apply_observations(merged, {2: [({(2, 5)}, None)] * 2})

    monkeypatch.setattr(transcribe, "analyze", fresh)
    monkeypatch.setattr(vision, "apply_visual", support)
    run(pid)
    assert client.get(endpoint).json()["rev"] == 1
    result = client.get(endpoint + "?rev=2").json()["score"]
    assert result["notes"][:2] == score.model_dump(mode="json")["notes"][:2]
    assert result["notes"][2]["visual_evidence"] == "tip" and result["notes"][2]["string"] == 2


@pytest.mark.parametrize(
    "video,paired,options,expected",
    [
        (False, False, {}, False),
        (True, False, {"auto_fretboard": False}, False),
        (True, True, {}, False),
        (True, True, {"video_offset": -0.5}, True),
        (True, False, {}, True),
    ],
)
def test_unmarked_video_requires_enabled_and_synced(
    client, monkeypatch, video, paired, options, expected
):
    from backend.app.pipeline import transcribe, video_phrase

    pid = client.post(
        "/api/projects", files={"file": ("demo.wav", study(2))}, data={"options": json.dumps(options)}
    ).json()["id"]
    with store.db(True) as conn:
        store.update(conn, pid, video=int(video), paired=int(paired))
    monkeypatch.setattr(worker.media, "unpack", lambda *_: (None, None))
    score = Score(duration=5, notes=[event("test", 1, 2)])
    monkeypatch.setattr(transcribe, "analyze", Mock(return_value=score))
    automatic = Mock(return_value=(0, 0, 0))
    monkeypatch.setattr(video_phrase, "apply_automatic", automatic)
    run(pid)
    detail = client.get(f"/api/projects/{pid}").json()
    assert automatic.called == expected
    assert detail["options"]["corners"] == []
    assert detail["score"]["notes"] == score.model_dump(mode="json")["notes"]
    if expected:
        assert automatic.call_args.args[0].video_offset == options.get("video_offset", 0)


def test_phrase_protects_boundaries_fixed_notes_and_private_metadata():
    s = Score(
        title="secret-project",
        duration=16,
        notes=[
            event("previous", 3, 1, 2),
            event("private-id", 4, 4, technique="vibrato"),
            event("fixed", 5, 1, locked=True),
            event("manual", 6, 2, source="manual"),
            event("visual", 7, 3, source="vision", visual_evidence="tip"),
            event("unassigned", 8, None),
            event("tail", 11, 4, 2),
            event("next", 12, 1),
        ],
        chords=[Chord(beat=3, name="Am"), Chord(beat=6, name="secret-message")],
    )
    before = s.model_dump_json()
    req = qwen.Request(note_id="fixed", goal="easy")
    content = '```json\n{"plan":"p1","reason":"保留原指型"}\n```'
    with patch.object(
        qwen, "call", return_value={"choices": [{"message": {"content": content}}]}
    ) as call:
        result = phrase.advise(s, req)
    assert s.model_dump_json() == before
    assert result["source"] == "qwen" and result["selected"] == "p1"
    assert (result["first_bar"], result["last_bar"], result["notes"]) == (2, 3, 6)
    text = call.call_args.args[1]["messages"][1]["content"]
    assert not any(v in text for v in ("secret-", "private-id", "vibrato"))
    payload = json.loads(text)
    assert payload["chords"] == [[3, "Am"]] and len(payload["neighbors"]) == 2
    assert any(o["changes"] for o in result["options"])
    for option in result["options"]:
        changes = {c["note_id"]: (c["string"], c["fret"]) for c in option["changes"]}
        assert set(changes) <= {"private-id", "tail", "unassigned"}
        positions = payload["plans"][option["id"]]
        assert len(positions) == 6 and positions[0][0] != 1 and positions[-1][0] != 1
        occupied = {}
        for n, pos in zip(s.notes[1:-1], positions, strict=True):
            assert tuple(pos) == changes.get(n.id, (n.string, n.fret))
            string, fret = pos
            if string:
                assert s.tuning[string - 1] + fret == n.pitch and occupied.get(string, 0) <= n.beat
                occupied[string] = n.beat + n.length


@pytest.mark.parametrize(
    "content",
    [
        "unstructured",
        '{"plan":"p99","reason":"wrong"}',
        '{"plan":"p0","reason":"extra","changes":[]}',
        '{"plan":"p0","reason":""}',
    ],
)
def test_phrase_falls_back_on_invalid_output(content):
    s = Score(duration=3, notes=[event("x", 0, 4)])
    with patch.object(qwen, "call", return_value={"choices": [{"message": {"content": content}}]}):
        result = phrase.advise(s, qwen.Request(note_id="x"))
    assert result["source"] == "local" and result["message"] and result["selected"] == "p0"
    assert result["options"][0]["changes"][0]["string"] == 1


def test_phrase_limits_and_network_fallback(monkeypatch):
    s = Score(duration=7, notes=[event("x", 0, 4, locked=True)])
    req = qwen.Request(note_id="x")
    with patch.object(qwen, "call") as call:
        assert not phrase.advise(s, req)["options"][0]["changes"]
        call.assert_not_called()
    s.notes[0].locked = False
    assert "未配置" in phrase.advise(s, req)["message"]
    for key in ("QWEN_MODEL", "QWEN_API_KEY", "QWEN_BASE_URL"):
        monkeypatch.setenv(key, "https://local.invalid")
    with patch.object(httpx.Client, "post", return_value=httpx.Response(401)):
        assert "认证失败" in phrase.advise(s, req)["message"]
    with patch.object(httpx.Client, "post", side_effect=httpx.ReadTimeout("offline")):
        assert phrase.advise(s, req)["source"] == "local"
    s.notes.extend(event(f"more{i}", 4, None) for i in range(49))
    assert len(phrase._window(s, "x")[2]) == 1
    with pytest.raises(ValueError, match="48"):
        phrase.advise(s, qwen.Request(note_id="more0"))
    with pytest.raises(ValueError, match="不存在"):
        phrase.advise(s, qwen.Request(note_id="missing"))


def test_fingering_save_preserves_stroke_order_and_checks_sustains(client):
    pid = client.post("/api/projects", files={"file": ("stroke.wav", study(2))}).json()["id"]
    first = event("treble", 0, 1)
    second = event("bass", 0, 3).model_copy(update={"start": 0.04, "pitch": 55, "fret": 0})
    score = Score(duration=5, notes=[first, second])
    with store.db(True) as conn:
        store.record(conn, pid, score, "analysis")
        store.update(conn, pid, status="ready", rev=1)
    base = f"/api/projects/{pid}"
    first.string, first.fret, first.locked = 2, 5, True
    assert client.put(base + "/score?base=1", json=score.model_dump()).is_success
    saved = client.get(base).json()["score"]["notes"]
    assert [(n["id"], n["start"]) for n in saved] == [("treble", 0), ("bass", 0.04)]
    first.string, first.fret = 3, 9
    assert client.put(base + "/score?base=2", json=score.model_dump()).status_code == 422
    assert client.get(base).json()["rev"] == 2


def test_phrase_rejects_stale_request_and_concurrent_save(client):
    pid = client.post("/api/projects", files={"file": ("demo.wav", study(2))}).json()["id"]
    score = Score(duration=5, notes=[event("x", 0, 4)])
    with store.db(True) as conn:
        store.record(conn, pid, score, "analysis")
        store.update(conn, pid, status="ready", rev=1)
    base = f"/api/projects/{pid}"
    url = base + "/phrase-advice?base=1"
    body = {"note_id": "x"}
    assert client.post(url, json=body).json()["source"] == "local"

    def concurrent(payload):
        assert client.put(base + "/score?base=1", json=score.model_dump()).status_code == 200
        return qwen.PhraseChoice(plan="p0", reason="ok")

    with patch.object(qwen, "rank_phrase", side_effect=concurrent) as rank:
        assert client.post(url, json=body).status_code == 409
        assert client.post(url, json=body).status_code == 409
        rank.assert_called_once()
    assert len(client.get(base).json()["history"]) == 2


def test_calibration_is_preview_only_and_handles_failure(client, monkeypatch):
    import cv2
    import numpy as np

    item = client.post("/api/projects", files={"file": ("practice.wav", study(2))}).json()
    pid = item["id"]
    base = f"/api/projects/{pid}"
    assert client.post(base + "/calibration").status_code == 409
    with store.db(True) as c:
        store.update(c, pid, status="ready")
    assert client.post(base + "/calibration").status_code == 422
    with store.db(True) as c:
        store.update(c, pid, video=1)
    capture = Mock()
    capture.read.return_value = (True, np.zeros((240, 320, 3), np.uint8))
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    assert client.post(base + "/calibration").json() == {"suggestion": None}
    capture.release.assert_called_once()
    invalid = {"corners": [[0, 0], [1, 1], [1, 0], [0, 1]]}
    assert client.post(base + "/retry", json=invalid).status_code == 422
    before = client.get(base).json()
    assert before["status"] == "ready" and before["options"]["corners"] == []
    assert not before["history"]
