"""Train a six-string dead-note classifier from IDMT-SMT-Guitar dataset2 (local research)."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import nn

from .app.pipeline import mute_model as mm

SEED = 137


def dataset(directories):
    allowed = ("DN_III_VIII_XIV", *(f"Lick{i}_{k}N" for i in (1, 6) for k in "FKM"))
    names = {f"{g}_{s}" for g in ("AR", "FS", "LP") for s in allowed}
    paths = {
        (p.stem, p.suffix): p
        for d in directories
        for p in d.rglob("*")
        if p.stem in names and p.suffix in (".wav", ".xml") and p.is_file()
    }
    groups = {}
    for name in sorted(names):
        wave = paths[name, ".wav"]
        audio, rate = sf.read(wave, dtype="float32")
        if rate != 44100 or audio.ndim != 1 or len(audio) > rate * 90:
            raise ValueError(name)
        audio = resample_poly(audio, 1, 2)
        events = ET.parse(paths[name, ".xml"]).findall(".//event")
        for e in events:
            t = float(e.findtext("onsetSec"))
            offset = float(e.findtext("offsetSec"))
            string = 7 - int(e.findtext("stringNumber"))
            dead = e.findtext("expressionStyle") == "DN"
            if (
                dead != ("_DN_" in name)
                or not 0.04 <= t < offset <= len(audio) / mm.RATE
                or not 1 <= string <= 6
            ):
                raise ValueError((name, t, offset, string))
            start = round(t * mm.RATE) - mm.BEFORE
            clip = audio[start : start + mm.SAMPLES].copy()
            if len(clip) != mm.SAMPLES or abs(clip).max() < 1e-5:
                raise ValueError((name, t))
            groups.setdefault(name[:2], []).append((string if dead else 0, clip / np.linalg.norm(clip)))
    return groups


def mixtures(rows, seed, size):
    rng = np.random.default_rng(seed)
    pool = {s: np.stack([x for k, x in rows if k == s]) for s in range(7)}
    for _ in range(size // 256):
        signals = np.zeros((256, mm.SAMPLES), dtype="f")
        targets = np.zeros((256, 7), dtype="f")
        for i, sound in enumerate(signals):
            n = rng.choice(5, p=[0.24, 0.36, 0.23, 0.13, 0.04])
            direction = rng.choice([-1, 1])
            strings = sorted(rng.choice(np.arange(1, 7), n, replace=False))[::direction]
            targets[i, 6] = bool(n)
            if n:
                targets[i, np.asarray(strings) - 1] = 1
            if not n or rng.random() < 0.25:
                strings.append(0)
            step = rng.integers(0, 125)
            shift = rng.integers(-200, 260)
            for j, s in enumerate(strings):
                clip = pool[s][rng.integers(len(pool[s]))]
                delay = int(shift + j * step if s else rng.integers(-220, 230))
                scale = rng.uniform(0.6, 1.2) if s or not n else rng.uniform(0.08, 0.5)
                sound[max(0, delay) : min(len(sound), len(sound) + delay)] += (
                    scale * clip[max(0, -delay) : len(sound) - max(0, delay)]
                )
        # Tilt the spectrum, vary gain and add soft clipping and recording noise.
        slope = rng.uniform(-0.55, 0.75, (len(signals), 1)).astype("f")
        signals[:, 1:] += slope * signals[:, :-1]
        signals = np.tanh(signals * rng.uniform(1, 18, (len(signals), 1)).astype("f"))
        signals += (
            rng.standard_normal(signals.shape, dtype="f")
            * signals.std(1, keepdims=True)
            * rng.uniform(0, 0.07, (len(signals), 1))
        )
        # Vary the cabinet and separation colour independently of string identity.
        # Smoothed random gains include the high roll-off of amplified guitar.
        band = np.fft.rfft(signals)
        knots = np.array([0, 120, 300, 600, 1200, 2400, 4200, 6000, 8200, 11025])
        freq = np.fft.rfftfreq(signals.shape[1], 1 / mm.RATE)
        gains = rng.normal(0, 0.55, (len(signals), len(knots)))
        gains[:, 7:] -= rng.uniform(0, 3, (len(signals), 1))
        for z, gain in zip(band, gains, strict=True):
            z *= np.exp(np.interp(freq, knots, gain))
        yield np.fft.irfft(band).astype("f"), targets


def train(rows):
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training", device, flush=True)
    data = [(mm.features(x), y) for x, y in mixtures(rows, SEED, 49152)]
    X, Y = [np.concatenate(a) for a in zip(*data, strict=True)]
    mean, scale = X.mean(0), X.std(0).clip(0.05)
    x, y = (
        torch.from_numpy(np.clip((X - mean) / scale, -2.8, 2.8)).to(device),
        torch.from_numpy(Y).to(device),
    )
    net = nn.Sequential(nn.Linear(mm.DIM, 96), nn.ReLU(), nn.Dropout(0.3), nn.Linear(96, 7)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    for _ in range(24):
        for idx in torch.randperm(len(y), device=device).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    w, b, out, bias = [p.detach().cpu().numpy().copy() for p in net.parameters()]
    return {"mean": mean, "scale": scale, "w": w.T, "b": b, "out": out.T, "bias": bias}


def evaluate(rows, model):
    y = np.array([s for s, _ in rows])
    q = mm.predict(model, np.stack([x for _, x in rows]))
    pred = np.argmax(q[:, :6], 1) + 1
    single = y != 0
    result = {
        "real_dead": int(single.sum()),
        "top1": int((pred == y).sum()),
        "detected": int((q[single, -1] >= 0.5).sum()),
        "controls": int((~single).sum()),
        "false_positive": int((q[~single, -1] >= 0.5).sum()),
        "confusion": [[int(((y == s) & (pred == k)).sum()) for k in range(1, 7)] for s in range(1, 7)],
    }
    batches = [(mm.predict(model, x), z) for x, z in mixtures(rows, SEED + 1, 4096)]
    probs, truth = [np.concatenate(a) for a in zip(*batches, strict=True)]
    multi = truth[:, :6].sum(1) >= 2
    actual = truth[multi, :6].astype(bool)
    guessed = probs[multi, :6] >= 0.35
    result["controlled_mixes"] = {
        "n": int(multi.sum()),
        "hits": int((actual & guessed).sum()),
        "pred": int(guessed.sum()),
        "ref": int(actual.sum()),
        "exact": int((actual == guessed).all(1).sum()),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = dataset(args.directories)
    model = train(groups["AR"] + groups["FS"])
    dest = args.output
    with dest.open("xb") as stream:
        np.savez(stream, **model)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".sha256").write_text(digest + "\n")
    result = {
        "seed": SEED,
        "sha256": digest,
        "train": ["AR", "FS"],
        "holdout": "LP",
        "evaluation": evaluate(groups["LP"], mm.load(dest)),
    }
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
