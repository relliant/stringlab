"""Measure SI-SDR improvement on reproducible mixtures of held-out guitar recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .app.pipeline import guitar_layers as layers
from .app.store import DATA
from .train_layers import read, recordings


def si_sdr(estimate, reference):
    """Use one gain for both channels so that pan errors count as distortion."""
    y = np.asarray(estimate, dtype=np.float64).ravel()
    s = np.asarray(reference, dtype=np.float64).ravel()
    y = y - y.mean()
    s = s - s.mean()
    if s @ s < 1e-10:
        raise ValueError("参考录音没有有效信号")
    projection = s * ((y @ s) / (s @ s))
    residual = y - projection
    return float(10 * np.log10((projection @ projection + 1e-10) / (residual @ residual + 1e-10)))


def examples(guitarset, electric, split):
    solo, comp = recordings(guitarset, electric, split)
    rng = np.random.default_rng(50)
    rate = layers.RATE

    def segment(path, drive):
        audio = read(path)
        start = rng.integers(rate, len(audio) - rate * 5)
        x = audio[start : start + 4 * rate]
        x = np.tanh(drive * x / (np.std(x) + 1e-8))
        return x / (np.std(x) + 1e-8) * 0.055

    for i, path in enumerate(solo):
        lead = segment(path, 1.4 if i % 2 else 0.22)
        back = segment(comp[i % len(comp)], 0.22 if i % 3 else 1.8)
        other = segment(comp[(i + 1) % len(comp)], 0.38)
        ratio = 10 ** ((i % 5 - 2) * 1.5 / 20)
        for mode in ("panned", "double", "mono"):
            a = np.stack([lead, lead], -1)
            b = np.stack([back, back], -1)
            if mode != "mono":
                a[:, 0] += 0.085 * np.roll(lead, 679)
                a[:, 1] += 0.10 * np.roll(lead, 1091)
                b[:, i % 2] *= 0.23
                if mode == "double":
                    b[:, i % 2] += other
                    b[:, 1 - i % 2] += 0.23 * other
            b *= ratio * np.std(a) / np.std(b)
            yield mode, path.name, a, b


def evaluate(args):
    torch.set_num_threads(3)
    net = layers.load(args.model)
    mono = layers.load(args.mono_model) if args.mono_model else None
    tracker = layers.load(args.tracking_model) if args.tracking_model else None
    rows = []
    for mode, name, a, b in examples(args.guitarset, args.electric, args.split):
        mix = a + b
        lead = layers.estimate(mix, net, mono, tracker)
        baseline = si_sdr(mix, a)
        rows.append(
            {
                "name": name,
                "mode": mode,
                "lead": si_sdr(lead, a) - baseline,
                "overdub": si_sdr(mix - lead, b) - si_sdr(mix, b),
                "mid": si_sdr(mix.mean(1), a.mean(1)) - baseline,
            }
        )
    with args.output.open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    for mode in ("panned", "double", "mono"):
        values = np.array(
            [[row[key] for key in ("lead", "overdub", "mid")] for row in rows if row["mode"] == mode]
        )
        print(
            mode,
            len(values),
            "mean dB (lead, overdub, mid)",
            values.mean(0).round(2),
            "improved (lead, overdub)",
            (values[:, :2] > 0).sum(0),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guitarset", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--electric", type=Path)
    cli.add_argument("--model", type=Path, default=DATA / "weights" / layers.WEIGHTS)
    cli.add_argument("--mono-model", type=Path, help="Enable adaptive separation with these weights")
    cli.add_argument("--split", choices=["validation", "test"], default="test")
    cli.add_argument("--tracking-model", type=Path, help="Track repeated guitar voices over time")
    args = cli.parse_args()
    if args.tracking_model and not args.mono_model:
        cli.error("--tracking-model requires --mono-model")
    evaluate(args)
