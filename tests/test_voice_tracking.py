from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backend.app.pipeline import overdrive


def test_matched_takes_use_identical_crops_and_speed(monkeypatch):
    torch = pytest.importorskip("torch")
    from backend import train_mono

    groups = (
        [Path("02_Jazz1-200-B_solo_mic.wav")],
        [
            Path("02_Jazz1-201-B_comp_mic.wav"),
            Path("03_Jazz1-200-B_comp_mic.wav"),
            Path("04_Jazz1-200-C_comp_mic.wav"),
        ],
    )
    assert train_mono.paired_takes(groups) == [(0, 1)]
    clip = torch.linspace(0, 20, 40000).sin()
    bank = SimpleNamespace(
        device="cpu",
        banks=[
            (clip, torch.tensor([0, 40000])),
            (torch.cat([torch.zeros(1200), clip]), torch.tensor([0, 1200, 41200])),
        ],
    )
    monkeypatch.setattr(train_mono, "targets", lambda a, b, aug: (a, b))
    a, b = train_mono.batch(bank, 4, frames=32, pairs=torch.tensor([[0, 1]]))
    torch.testing.assert_close(
        a, b / b.square().mean(-1, keepdim=True).sqrt(), atol=1.0e-6, rtol=1.0e-5
    )


def test_training_rejects_crops_crossing_a_take_boundary(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from backend import train_mono

    paths = ([Path("02_X_solo_mic.wav")], [Path("03_X_comp_mic.wav")])
    monkeypatch.setattr(train_mono, "recordings", lambda *args: paths)
    bank = SimpleNamespace(banks=[(None, torch.tensor([0, 400000, 410000]))])
    monkeypatch.setattr(train_mono, "Mixtures", lambda *args: bank)
    args = SimpleNamespace(
        device="cpu",
        seed=1,
        guitarset=tmp_path,
        electric=None,
        initial=None,
        tracking=True,
        acoustic=True,
    )
    with pytest.raises(ValueError, match="录音过短"):
        train_mono.train(args)


def test_tracking_pack_and_legacy_initialization(tmp_path):
    torch = pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as gl
    from backend.train_mono import pack_tracking

    def save(name, model):
        path = tmp_path / name
        np.savez(path, **{k: v.numpy() for k, v in model.state_dict().items()})
        return path

    with torch.inference_mode():
        net = gl.LayerMask().eval()
        x = torch.randn(1, 5, 128, 37)
        plain = save("legacy.npz", net)
        initial = gl.load(plain)(x)
        net.memory = gl.VoiceMemory(48)
        torch.testing.assert_close(net(x), initial)
        first = save("short.npz", net)
        net.memory.project.weight.fill_(0.01)
        last = save("long.npz", net)
        pair = tmp_path / "pair.npz"
        with pytest.raises(ValueError, match="追踪"):
            pack_tracking(plain, last, pair)
        pack_tracking(first, last, pair)
        with pytest.raises(FileExistsError):
            pack_tracking(first, last, pair)
        result = gl.load(pair)(x)
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, (net(x) + initial) * 0.5 + 0.1)


@pytest.mark.parametrize("amount", [0.0, 0.4, 1.0])
def test_shared_pan_tracks_dynamics_and_keeps_polarity(monkeypatch, amount):
    torch = pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as gl

    noise = np.random.default_rng(7).normal(0, 0.1, 12000).astype("f")
    x = np.stack([noise, -noise], axis=1)

    def saturation(signal, rate):
        assert rate == gl.RATE
        np.testing.assert_array_equal(signal, 2 * noise)
        return amount

    monkeypatch.setattr(overdrive, "saturation", saturation)
    mono = Mock(side_effect=lambda v: torch.zeros_like(v[:, 0]))
    tracker = Mock(side_effect=lambda v: torch.ones_like(v[:, 0]))
    stereo = Mock(side_effect=AssertionError("unexpected stereo path"))
    y = gl.estimate(x, stereo, mono, tracker)
    assert tracker.call_count == int(amount < 1) and mono.call_count == int(amount > 0)
    np.testing.assert_allclose(y, x / (1 + np.exp(-0.75 * (1 - amount))), atol=1e-6)


def test_tracking_bypasses_stereo_and_silence():
    torch = pytest.importorskip("torch")
    from backend.app.pipeline import guitar_layers as gl

    def mask(x):
        return torch.zeros_like(x[:, 0])

    tracker = Mock(side_effect=AssertionError("unexpected tracking"))
    stereo = np.random.default_rng(98).normal(size=(15000, 2)).astype("f")
    np.testing.assert_array_equal(gl.estimate(stereo, mask, mask, tracker), gl.estimate(stereo, mask))
    assert not gl.estimate(np.zeros((1, 2)), mask, mask, tracker).any()
    assert np.isfinite(gl.estimate(np.ones((4, 2), dtype="f"), mask, mask, mask)).all()
