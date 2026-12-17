import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app import store, worker
from backend.app.demo import study
from backend.app.domain.score import Score
from backend.app.main import app
from backend.app.pipeline import separation as sep
from backend.app.pipeline import transcribe


def write_track(path, samples):
    sf.write(path, samples, sep.RATE, subtype="PCM_24")


@pytest.fixture
def bus(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    folder = tmp_path / "example" / "cache"
    folder.mkdir(parents=True)
    wav = folder / "main.wav"
    write_track(wav, np.random.default_rng(8).uniform(-0.1, 0.1, (22050, 2)))
    return wav


@pytest.fixture
def models(monkeypatch):
    def instruments(wav, dest, progress):
        for part in sep.SOURCES:
            write_track(dest / f"{part}.flac", sf.read(wav)[0] / 6)

    def split(wav, dest, progress, *, mono_model=None, tracking_model=None):
        for part in sep.LAYERS:
            write_track(dest / f"{part}.flac", sf.read(wav)[0] / 12)

    one = Mock(side_effect=instruments)
    two = Mock(side_effect=split)
    monkeypatch.setattr(sep, "_demucs", one)
    monkeypatch.setattr(sep, "_layers", two)
    monkeypatch.setattr(sep, "layer_available", lambda: True)
    return one, two


def test_reuse_complete_groups_and_repair_only_broken_stems(bus, models):
    one, two = models
    bus.with_name("guitar.wav").write_bytes(b"old single track cache")
    tracks, notices = sep.separate(bus, Mock())
    assert not notices and set(tracks) == set(sep.SOURCES + sep.LAYERS)
    assert sep.separate(bus, Mock())[0] == tracks
    assert one.call_count == two.call_count == 1
    tracks["lead"].write_bytes(b"broken")
    assert len(sep.available(bus.parent.parent)[0]) == 6
    assert sep.separate(bus, Mock())[0] == tracks
    assert one.call_count == 1 and two.call_count == 2
    tracks["drums"].unlink()
    assert not sep.available(bus.parent.parent)[0]
    assert sep.separate(bus, Mock())[0] == tracks
    assert one.call_count == 2 and two.call_count == 3


def test_missing_or_corrupt_layer_model_keeps_six_tracks(bus, models, monkeypatch):
    one, two = models
    monkeypatch.setattr(sep, "layer_available", lambda: False)
    tracks, warnings = sep.separate(bus, Mock())
    assert set(tracks) == set(sep.SOURCES) and warnings == [sep.MISSING]
    monkeypatch.setattr(sep, "layer_available", lambda: True)
    assert len(sep.separate(bus, Mock())[0]) == 9
    assert one.call_count == two.call_count == 1


def test_weight_validation_and_cached_model_integrity(bus, monkeypatch):
    folder = store.DATA / "weights"
    folder.mkdir()
    assert not sep.layer_available()
    (folder / sep.LAYER_NAME).write_bytes(b"not a model")
    assert not sep.layer_available()
    (folder / sep.NAME).write_bytes(b"bad")
    with pytest.raises(ValueError, match="损坏"):
        sep.weights()


@pytest.mark.parametrize("cancel_at", [0.64, 0.99])
def test_cancel_hides_unfinished_files(bus, models, cancel_at):
    def progress(value, msg):
        if value >= cancel_at:
            raise worker.Cancelled()

    with pytest.raises(worker.Cancelled):
        sep.separate(bus, progress)
    assert not (bus.parent / "building-stems").exists()
    assert len(sep.available(bus.parent.parent)[0]) == (0 if cancel_at == 0.64 else 6)
    assert len(sep.separate(bus, Mock())[0]) == 9


def test_short_stem_is_not_published(bus, models):
    def fail(wav, dest, progress):
        write_track(dest / "lead.flac", np.ones((20, 2)))

    models[1].side_effect = fail
    with pytest.raises(ValueError, match="长度"):
        sep.separate(bus, Mock())
    assert not (bus.parent / "building-stems").exists()
    assert len(sep.available(bus.parent.parent)[0]) == 6


@pytest.mark.parametrize(("n", "channels", "rate"), [(0, 2, 44100), (1000, 1, 44100), (1000, 2, 22050)])
def test_invalid_input(bus, n, channels, rate):
    sf.write(bus, np.zeros((n, channels)), rate)
    with pytest.raises(ValueError, match="双声道"):
        sep.separate(bus, Mock())


def test_upgrade_only_rebuilds_derived_guitar_tracks(bus, models, monkeypatch):
    one, two = models
    tracks, _ = sep.separate(bus, Mock())
    stamp = tracks["guitar"].stat().st_mtime_ns
    monkeypatch.setattr(sep, "mono_available", lambda: True)
    assert len(sep.available(bus.parent.parent)[0]) == 9
    assert sep.separate(bus, Mock())[0] == tracks
    assert two.call_args.kwargs["mono_model"].name == sep.MONO_NAME
    assert tracks["guitar"].stat().st_mtime_ns == stamp
    assert sep.separate(bus, Mock())[0] == tracks
    monkeypatch.setattr(sep, "mono_available", lambda: False)
    assert sep.separate(bus, Mock())[0] == tracks
    assert one.call_count == 1 and two.call_count == 2


def test_tracking_checksum_and_api_status(bus, monkeypatch):
    folder = store.DATA / "weights"
    folder.mkdir()
    path = folder / sep.TRACKING_NAME
    monkeypatch.setattr(sep, "find_spec", lambda name: True)
    monkeypatch.setattr(sep, "TRACKING_SHA", hashlib.sha256(b"pair").hexdigest())
    client = TestClient(app)
    assert not sep.tracking_available()
    path.write_bytes(b"corrupt")
    assert not client.get("/api/status").json()["tracking_model"]
    path.write_bytes(b"pair")
    assert client.get("/api/status").json()["tracking_model"]


def test_tracking_upgrade_preserves_completed_audio_on_cancel_or_missing_weights(
    bus, models, monkeypatch
):
    instruments, layers = models
    monkeypatch.setattr(sep, "mono_available", lambda: True)
    tracks, _ = sep.separate(bus, Mock())
    assert layers.call_args.kwargs == {"mono_model": store.DATA / "weights" / sep.MONO_NAME}
    manifest = tracks["lead"].with_name("manifest.json")
    old = manifest.read_bytes()
    assert sep.MONO_VERSION in json.loads(old)["version"]
    monkeypatch.setattr(sep, "tracking_available", lambda: True)
    assert len(sep.available(bus.parent.parent)[0]) == 9
    assert layers.call_count == 1
    with pytest.raises(worker.Cancelled):
        sep.separate(bus, Mock(side_effect=worker.Cancelled))
    assert manifest.read_bytes() == old
    assert sep.separate(bus, Mock())[0] == tracks
    assert layers.call_args.kwargs["tracking_model"].name == sep.TRACKING_NAME
    stamp = tracks["guitar"].stat().st_mtime_ns
    assert json.loads(manifest.read_text())["version"] == f"{sep.TRACKING_VERSION}-{stamp}"
    for name in ("tracking_available", "mono_available", "layer_available"):
        monkeypatch.setattr(sep, name, lambda: False)
    assert sep.separate(bus, Mock()) == (tracks, [])
    assert len(sep.available(bus.parent.parent)[0]) == 9
    assert instruments.call_count == 1 and layers.call_count == 3


def test_tracking_requires_mono_weights(bus, models, monkeypatch):
    monkeypatch.setattr(sep, "tracking_available", lambda: True)
    assert len(sep.separate(bus, Mock())[0]) == 9
    assert not models[1].call_args.kwargs


def test_corrupt_mono_model_falls_back_to_basic_split(bus, models):
    assert not sep.mono_available()
    folder = store.DATA / "weights"
    folder.mkdir()
    (folder / sep.MONO_NAME).write_bytes(b"wrong fingerprint")
    assert not sep.mono_available()
    assert len(sep.separate(bus, Mock())[0]) == 9
    assert not models[1].call_args.kwargs.get("mono_model")


@pytest.mark.parametrize("balance", [(1, 1), (1, 0), (0.3, 1), (-1, 1), (0.95, 1)])
def test_shared_pan_uses_mono_model_and_preserves_channels(balance):
    torch = pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as gl

    def constant(x):
        assert torch.isfinite(x).all() and x.shape[1:3] == (5, 512)
        return torch.zeros_like(x[:, 0])

    net = Mock(side_effect=AssertionError("stereo model used for shared pan"))
    y = np.random.default_rng(123).normal(0, 0.1, (12000, 1)).astype("f") * np.array(balance, dtype="f")
    output = gl.estimate(y, net, constant)
    np.testing.assert_allclose(output, y * 0.5, atol=1e-6)
    np.testing.assert_allclose(gl.estimate(y[:, ::-1], net, constant), output[:, ::-1], atol=1e-6)
    assert not gl.estimate(np.zeros((1, 2), dtype="f"), net, constant).any()


def test_solo_protection_and_stereo_ambient_bypass():
    torch = pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as gl

    def constant(x):
        return torch.zeros_like(x[:, 0])

    y = np.sin(2 * np.pi * 220 * np.arange(25000) / gl.RATE).astype("f")
    mono = np.repeat(y[:, None], 2, -1)
    assert np.std(mono - gl.estimate(mono, constant, constant)) < 0.2 * np.std(mono)
    x = np.random.default_rng(72).normal(0, 0.1, (15000, 2)).astype("f")
    np.testing.assert_array_equal(
        gl.estimate(x, constant), gl.estimate(x, constant, Mock(side_effect=AssertionError))
    )


def test_mask_silent_mono_and_stereo_mirror():
    torch = pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as layer

    class Dummy(torch.nn.Module):
        def forward(self, x):
            return x[:, 2] + x[:, 3]

    model = Dummy()
    silence = np.zeros((111, 2), dtype="f")
    assert not layer.estimate(silence, model).any()
    x = np.random.default_rng(46).normal(0, 0.125, (9831, 2)).astype("f")
    y = layer.estimate(x, model)
    assert x.shape == y.shape
    np.testing.assert_allclose(layer.estimate(x[:, ::-1], model), y[:, ::-1], atol=1e-6)
    mono = x[:, [0, 0]]
    np.testing.assert_allclose(layer.estimate(mono, model), mono * 0.5, atol=1e-6)


def test_exact_complement_across_blocks_clipping_and_short_tail(bus, monkeypatch):
    pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as layer

    block = layer.HOP * 512
    x = np.zeros((block * 2 + 7, 2))
    x[:, 0] = 0.125
    x[:, 1] = -0.125
    write_track(bus, x)
    monkeypatch.setattr(layer, "load", lambda _: None)
    values = iter([0.25, -2.0, 0.25])
    monkeypatch.setattr(layer, "estimate", lambda audio, model: np.full_like(audio, next(values)))
    a, b = bus.with_name("lead.flac"), bus.with_name("overdub.flac")
    report = Mock()
    layer.split(bus, a, b, None, report)
    left, right = sf.read(a)[0], sf.read(b)[0]
    assert report.call_count == 3 and max(abs(left).max(), abs(right).max()) <= 1
    assert np.max(abs(np.diff(left, axis=0))) < 0.001
    np.testing.assert_array_equal(left + right, x)


def test_practice_mix_and_weak_signal(bus, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as layer

    (bus.parent.parent / "stems").mkdir()
    (tmp_path / "weights").mkdir()
    monkeypatch.setattr(layer, "load", lambda _: None)
    monkeypatch.setattr(layer, "estimate", lambda a, net: a * 0.65)

    def passthrough(wav, dest, progress):
        for part in sep.SOURCES:
            write_track(dest / f"{part}.flac", sf.read(wav)[0])

    monkeypatch.setattr(sep, "_demucs", passthrough)
    monkeypatch.setattr(sep, "layer_available", lambda: True)
    tracks, _ = sep.separate(bus, Mock())
    read = lambda name: sf.read(tracks[name])[0]
    np.testing.assert_allclose(read("backing") + read("lead"), sf.read(bus)[0], atol=2e-7)
    np.testing.assert_array_equal(read("lead") + read("overdub"), read("guitar"))
    write_track(bus, np.zeros((4000, 2)))
    assert "弱" in sep.separate(bus, Mock())[1][0]


@pytest.mark.parametrize(
    "opts,track",
    [
        ({}, "original"),
        ({"separate": True}, "guitar"),
        ({"track": "lead"}, "lead"),
        ({"track": "overdub"}, "overdub"),
        ({"separate": True, "track": "original"}, "original"),
    ],
)
def test_target_selection(opts, track):
    opt = store.Options(**opts)
    assert opt.track == track and opt.separate == (track != "original")


def test_stems_lifecycle_and_versions(tmp_path, monkeypatch, models):
    monkeypatch.setattr(store, "DATA", tmp_path)
    store.setup()
    client = TestClient(app)
    res = client.post(
        "/api/projects",
        files={"file": ("a.wav", study(2))},
        data={"options": json.dumps({"stems_only": True})},
    )
    pid = res.json()["id"]
    base = "/api/projects/" + pid

    def run(opts=None):
        if opts is not None:
            assert client.post(base + "/retry", json=opts).is_success
        with store.db(True) as c:
            state = store.fetch(c, pid)
            store.update(c, pid, status="running")
        worker.process(pid, state["run"])
        return client.get(base).json()

    analyze = Mock(side_effect=lambda *args, **kwargs: Score(duration=5))
    monkeypatch.setattr(transcribe, "analyze", analyze)
    p = run()
    assert p["status"] == "ready" and p["score"] is None and not p["history"] and not analyze.called
    assert "lead.flac" in p["assets"] and len(p["assets"]) == 10
    response = client.get(base + "/media/lead.flac", headers={"Range": "bytes=0-3"})
    assert (
        response.status_code == 206
        and response.content == b"fLaC"
        and response.headers["content-type"] == "audio/flac"
    )
    for name in ["manifest.json", "overdub.wav", "main.wav", "source", "missing.flac"]:
        assert client.get(base + "/media/" + name).status_code == 404
    assert client.post(base + "/retry", json={"track": "other"}).status_code == 422
    assert client.post(base + "/retry", json={"stems_only": True, "section": [1, 2]}).status_code == 422
    first = run({"track": "lead"})
    assert (
        analyze.call_args.args[0].name == "main.wav"
        and analyze.call_args.args[1].name == "lead.flac"
        and analyze.call_args.kwargs["guitar_bus"].name == "guitar.flac"
    )
    assert first["score"]["track"] == "lead" and first["rev"] == 1
    with store.db(True) as c:
        store.update(c, pid, video=1)
    assist = Mock(side_effect=AssertionError("do not use video for overdub"))
    monkeypatch.setattr(worker, "video_assist", assist)
    p = run({"track": "overdub"})
    assert analyze.call_args.args[1].name == "overdub.flac" and not assist.called
    assert analyze.call_args.kwargs["guitar_bus"] is None
    assert p["rev"] == 1 and p["pending"] == 2 and p["score"] == first["score"]
    assert [h["track"] for h in p["history"]] == ["overdub", "lead"]
    assert client.get(base + "?rev=2").json()["score"]["track"] == "overdub"
    retained = run({"stems_only": True})
    assert (
        retained["history"] == p["history"]
        and retained["pending"] == 2
        and retained["score"] == first["score"]
    )
    assert models[0].call_count == models[1].call_count == 1
    monkeypatch.setattr(store, "CACHE_LIMIT", 0)
    store.trim_cache()
    assert client.get(base + "/media/overdub.flac").is_success
    assert (tmp_path / pid / "layers" / "lead.flac").is_file()
    assert client.post(base + "/restore/2?base=1").is_success
    assert client.get(base).json()["score"]["track"] == "overdub"


def test_region_new_track_is_mixed():
    current = Score(duration=3, track="lead")
    other = Score(duration=3, track="overdub")
    assert worker.merge_region(current, other, (0, 1)).track == "mixed"
