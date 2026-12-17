"""Second-stage separation of a stereo guitar bus into foreground and overdubs.

The network predicts a shared mask for the two channels. The complementary
signal retains each channel's phase and everything rejected by the lead mask.
"""

import itertools
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

RATE = 44100
FFT = 4096
HOP = 512
WEIGHTS = "guitar_layers.npz"


def _block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class VoiceMemory(nn.Module):
    """Trace recurring partials within each frequency region across a phrase."""

    def __init__(self, channels):
        super().__init__()
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, x):
        # Time attends to time within a band, so a repeated chord can supply
        # context even when the intervening melody moved to a different band.
        q, k, v = self.qkv(x).permute(0, 2, 3, 1).chunk(3, dim=-1)
        history = F.scaled_dot_product_attention(q, k, v)
        return x + self.project(history.permute(0, 3, 1, 2))


class LayerMask(nn.Module):
    def __init__(self, *, tracking=False):
        super().__init__()
        widths = [12, 20, 32, 48, 64, 96]
        self.down = nn.ModuleList(
            _block(a, b, 2 if i else 1) for i, (a, b) in enumerate(zip([5] + widths, widths))
        )
        self.up = nn.ModuleList(_block(a + b, a) for a, b in reversed(list(itertools.pairwise(widths))))
        self.out = nn.Conv2d(widths[0], 1, 1)
        self.memory = VoiceMemory(widths[3]) if tracking else None

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x)
            if i == 3 and self.memory is not None:
                x = self.memory(x)
            skips.append(x)
        for layer, skip in zip(self.up, reversed(skips[:-1])):
            x = layer(torch.cat([F.interpolate(x, size=skip.shape[2:]), skip], 1))
        return self.out(x).squeeze(1)


def spectrum(audio):
    shape = audio.shape
    return torch.stft(
        audio.reshape(-1, shape[-1]),
        FFT,
        HOP,
        window=torch.hann_window(FFT, device=audio.device),
        pad_mode="constant",
        return_complex=True,
    ).reshape(*shape[:-1], FFT // 2 + 1, -1)


def bands(power):
    # Retain individual FFT bins over the fundamental and low harmonics.
    # Upper partials need progressively less frequency resolution.
    low = power[..., :256, :]
    mid = power[..., 256:768, :].unflatten(-2, (128, 4)).mean(-2)
    high = power[..., 768:2048, :].unflatten(-2, (128, 10)).mean(-2)
    return torch.cat([low, mid, high], -2)


def features(mix):
    left, right = mix.unbind(1)
    a, b, c, d = bands(
        torch.stack(
            [
                left.abs().square(),
                right.abs().square(),
                (left + right).abs().square(),
                (left - right).abs().square(),
            ],
            1,
        )
    ).unbind(1)
    power = (a + b).clamp_min(1e-10)
    ref = power.mean((-2, -1), keepdim=True).clamp_min(1e-9)
    level = (power / ref).clamp_min(1e-8).log() * 0.2
    width = ((d + 0.0001 * power) / (c + 0.0001 * power + 1e-10)).clamp_min(1e-8).log() * 0.25
    pan = (a - b) / power
    freq = torch.linspace(-1, 1, power.size(-2), device=mix.device)[None, :, None].expand_as(level)
    return torch.stack([level, width, pan, pan.abs(), freq], 1)


def mono_features(mix):
    """Level, temporal contrast, attack flux, spectral contrast and frequency."""
    power = bands(mix.abs().square())
    ref = power.mean((-2, -1), keepdim=True).clamp_min(1e-9)
    level = (power / ref).clamp_min(1e-8).log() * 0.2
    local = F.avg_pool2d(level, (1, 33), 1, (0, 16), count_include_pad=False)
    nearby = F.avg_pool2d(level, (9, 1), 1, (4, 0), count_include_pad=False)
    flux = (
        level - F.pad(level[..., :-3], (3, 0), mode="replicate")
        if level.size(-1) > 3
        else torch.zeros_like(level)
    )
    freq = torch.linspace(-1, 1, level.size(-2), device=mix.device)[None, :, None]
    return torch.stack([level, level - local, flux, level - nearby, freq.expand_as(level)], 1)


class TrackingMask(nn.ModuleList):
    """Combine networks trained with short and long phrase windows."""

    def forward(self, x):
        return (self[0](x) + self[1](x)) * 0.5 + 0.1


def load(path: Path):
    with np.load(path, allow_pickle=False) as data:
        if "0.memory.qkv.weight" in data:
            net = TrackingMask(LayerMask(tracking=True) for _ in range(2))
        else:
            net = LayerMask(tracking="memory.qkv.weight" in data)
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
    return net.eval()


def _expand(mask):
    low, mid, high = mask.split([256, 128, 128], dim=-2)
    return torch.cat(
        [low, mid.repeat_interleave(4, -2), high.repeat_interleave(10, -2), high[..., -1:, :]], -2
    )


def _stereo_mask(z, net):
    x = features(z)
    # A mirrored mix should yield a mirrored split. Only signed pan flips.
    mirror = x.clone()
    mirror[:, 2].neg_()
    logits = net(torch.cat([x, mirror], 0)).mean(0)
    # Preserve more of the foreground on stereo attacks. Avoid the stereo
    # prior when the two channels carry essentially the same signal.
    side = (z[:, 0] - z[:, 1]).abs().square().sum()
    stereo = (side / z.abs().square().sum().clamp_min(1.0e-9) / 0.005).clamp(0, 1)
    return torch.sigmoid((logits + 1.2 * stereo) * (1 + 0.25 * stereo))


def _solo_strength(signal):
    """How much voiced energy follows one harmonic series per frame?"""
    power = bands(signal.abs().square())
    level = power.sum(0)
    voiced = level > 0.03 * level.mean()
    if voiced.sum() < 8:
        return 0.0
    # Search at 1/3 semitone resolution and allow for Hann main-lobe width.
    pitches = torch.arange(36, 90, 1 / 3, device=signal.device)
    fundamental = (440 * 2 ** ((pitches - 69) / 12) * FFT / RATE)[:, None]
    bins = torch.arange(256, device=signal.device)[None, :]
    harmonic = (bins / fundamental).round()
    comb = (harmonic >= 1) & ((bins - harmonic * fundamental).abs() < 1.55)
    fractions = power[:256, voiced] / level[voiced].clamp_min(1e-10)
    explained = (comb.float() @ fractions).amax(0).mean()
    return float(((explained - 0.82) / 0.07).clamp(0, 1))


def _adaptive_mask(z, net, mono, tracker=None, audio=None):
    left, right = z[0]
    power = z[0].abs().square()
    a, b = power.sum((-2, -1)).unbind()
    cross = left * right.conj()
    dot = cross.real.sum()
    total = (a + b).clamp_min(1e-10)
    # Fraction of power outside the dominant stereo direction. This also
    # detects a mono guitar bus panned entirely to one side.
    residual = 0.5 * (1 - torch.hypot(a - b, 2 * dot) / total)
    spatial = ((residual - 0.001) / 0.0009).clamp(0, 1)
    if spatial > 0:
        stereo = _stereo_mask(z, net)
        # Only question the centered-lead assumption on dry, strongly
        # directional mixes. Ambient reflections also move partials off center.
        dry = ((0.06 - cross.imag.abs().sum() / total) / 0.02).clamp(0, 1)
        if spatial == 1 and dry == 0:
            return stereo
    signal = left + right if dot >= 0 else left - right
    x = mono_features(signal[None])
    track = 0.0
    if tracker is not None and spatial < 1:
        from .overdrive import saturation

        waveform = audio[:, 0] + audio[:, 1] if dot >= 0 else audio[:, 0] - audio[:, 1]
        # The melody tracker relies on dynamics lost to heavy compression.
        # Crossfade into the pedal-trained model as those dynamics disappear.
        track = (1.0 - saturation(waveform, RATE)) * (1.0 - float(spatial))
    if track >= 1:
        logits = tracker(x)[0]
    else:
        logits = mono(x)[0]
        if track > 0:
            logits = torch.lerp(logits, tracker(x)[0], track)
    melody = torch.sigmoid(0.75 * logits)
    if spatial < 1:
        # A clear single line should stay together even when its timbre
        # resembles rhythm guitar. Keep a residual for ambiguous unisons.
        melody = melody + (1 - melody) * (0.8 * _solo_strength(signal))
    if spatial == 0:
        return melody
    weight = bands(power.sum(0))
    weight = weight / weight.sum().clamp_min(1e-10)
    covariance = (weight * (melody - (weight * melody).sum()) * stereo).sum()
    # If the two masks consistently pick opposite sources, put the
    # off-center performance in front. Fade uncertain cases toward the
    # timbre model instead of swapping an entire passage on a threshold.
    disagreement = ((-covariance - 0.01) / 0.03).clamp(0, 1) * dry
    reverse = ((-covariance - 0.04) / 0.05).clamp(0, 1)
    directed = torch.lerp(stereo, torch.lerp(melody, 1 - stereo, reverse), disagreement)
    return directed if spatial == 1 else torch.lerp(melody, directed, spatial)


@torch.inference_mode()
def estimate(audio, net, mono=None, tracker=None):
    if audio.ndim != 2 or audio.shape[1] != 2 or not len(audio):
        raise ValueError("需要非空双声道吉他轨")
    if not np.isfinite(audio).all():
        raise ValueError("吉他音轨包含非有限数值")
    if not np.any(audio):
        return np.zeros_like(audio, dtype=np.float32)
    z = spectrum(torch.from_numpy(audio.T.copy()).float().unsqueeze(0))
    mask = _stereo_mask(z, net) if mono is None else _adaptive_mask(z, net, mono, tracker, audio)
    lead = torch.istft(z[0] * _expand(mask), FFT, HOP, window=torch.hann_window(FFT), length=len(audio))
    return lead.T.numpy()


def split(
    guitar: Path,
    lead: Path,
    overdub: Path,
    model: Path,
    progress,
    *,
    mono_model: Path | None = None,
    tracking_model: Path | None = None,
):
    net = load(model)
    mono = load(mono_model) if mono_model is not None else None
    tracker = load(tracking_model) if tracking_model is not None else None
    block = HOP * 512
    context = HOP * 96
    overlap = HOP * 16
    fade = np.linspace(0.0, 1.0, overlap, dtype="float32")[:, None]
    previous = None
    with (
        sf.SoundFile(guitar) as src,
        sf.SoundFile(lead, "w", RATE, 2, subtype="PCM_24") as main,
        sf.SoundFile(overdub, "w", RATE, 2, subtype="PCM_24") as backing,
    ):
        if not len(src) or src.channels != 2 or src.samplerate != RATE:
            raise ValueError("需要非空 44.1 kHz 双声道吉他轨")
        for start in range(0, len(src), block):
            progress(start / len(src))
            first = max(0, start - context)
            src.seek(first)
            audio = src.read(start - first + block + context, dtype="float32", always_2d=True)
            region = slice(start - first, start - first + block)
            prediction = (
                estimate(audio, net, mono, tracker) if mono is not None else estimate(audio, net)
            )
            foreground = prediction[region]
            if previous is not None:
                n = len(previous)
                foreground[:n] = previous + (foreground[:n] - previous) * fade[:n]
            previous = prediction[region.stop : region.stop + overlap].copy()
            source = audio[region]
            if not np.isfinite(foreground).all():
                raise ValueError("吉他分层模型输出异常")
            # Quantize once to the exact PCM grid, preserving the sum even at clipping peaks.
            unit = 2**23
            foreground = np.rint(foreground * unit)
            samples = np.rint(source * unit)
            foreground = np.clip(
                foreground,
                np.maximum(-unit, samples - (unit - 1)),
                np.minimum(unit - 1, samples + unit),
            )
            main.write(foreground / unit)
            backing.write((samples - foreground) / unit)
