"""Train the local two-way guitar mask on mixtures with known component signals."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.nn import functional as F

from .app.pipeline.guitar_layers import HOP, RATE, WEIGHTS, LayerMask, bands, features, spectrum


def recordings(folder, electric, split):
    players = {"train": {"02", "03", "04", "05"}, "validation": {"01"}, "test": {"00"}}[split]
    lead = []
    rhythm = []
    for path in sorted(folder.rglob("*_mic.wav")):
        if path.name[:2] not in players:
            continue
        if path.name.endswith("_solo_mic.wav"):
            lead.append(path)
        if path.name.endswith("_comp_mic.wav"):
            rhythm.append(path)
    if electric:
        for i in {"train": range(1, 5), "validation": [], "test": range(5, 13)}[split]:
            (path,) = electric.rglob(f"{i:02d}.wav")
            lead.append(path)
    if not lead or not rhythm:
        raise ValueError("需要 GuitarSet 独奏及伴奏录音")
    return lead, rhythm


def read(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != RATE:
        y = resample_poly(y, RATE, sr)
    return y


class Mixtures:
    def __init__(self, paths, device):
        self.device = device
        self.banks = []
        for group in paths:
            audio = [read(p) for p in group]
            bounds = torch.tensor([0] + [len(y) for y in audio], device=device).cumsum(0)
            self.banks.append((torch.from_numpy(np.concatenate(audio)).to(device), bounds))

    def batch(self, n, mono=False, wide=False):
        device = self.device

        def rand():
            return torch.rand(n, 1, device=device)

        length = HOP * 128 - 1
        t = torch.arange(length, device=device)[None, :]

        def crop(bank):
            audio, bounds = self.banks[bank]
            ids = torch.randint(len(bounds) - 1, (n,), device=device)
            begin = bounds[ids, None]
            span = bounds[ids + 1, None] - begin
            speed = 0.8 + rand() * 0.43
            start = begin + (rand() * (span - speed * length - 2)).floor()
            pos = t * speed
            ix = (pos.floor() + start).long()
            x = torch.lerp(audio[ix], audio[ix + 1], pos.frac())
            return x / x.square().mean(-1, keepdim=True).sqrt().clamp_min(0.004)

        def guitar(y):
            # Clean, compressed, driven and gated electric approximations.
            drive = 10 ** (rand() * 1.8 - 1)
            shaped = torch.tanh(y * drive)
            shaped = shaped + (0.12 * rand()) * shaped.square()
            y = shaped - shaped.mean(-1, keepdim=True)
            delay = (rand() * 14 + 1).long()
            y = y + (0.96 * rand() - 0.46) * torch.gather(y, 1, (t - delay).clamp_min(0))
            return y / y.square().mean(-1, keepdim=True).sqrt().clamp_min(0.04)

        def stereo(y, pan, ambience):
            def channel(gain):
                delta = (rand() * 1750 + 100).long()
                reflected = torch.gather(y, 1, (t - delta).clamp_min(0))
                return y * gain + ambience * reflected

            return torch.stack([channel(1 + pan), channel(1 - pan)], 1)

        centered = (rand() < 0.28) if not mono else torch.ones(n, 1, device=device, dtype=torch.bool)
        lead = guitar(crop(0))
        rhythm = guitar(torch.where(rand() < 0.18, crop(0), crop(1)))
        double = guitar(crop(1))
        side = torch.sign(rand() - 0.5) * (0.17 + 0.82 * rand())
        if wide:
            # A single player can play chords or octaves. Keep the two notes
            # together through distortion and through the same stereo effect.
            chords = (rand() < 0.22) & ~centered
            lead = torch.where(chords, guitar(lead + 0.8 * crop(1)), lead)
            lead = stereo(lead, (rand() - 0.5) * (0.24 + 0.35 * (rand() < 0.22)), rand() ** 2 * 0.50)
        else:
            lead = stereo(lead, (rand() - 0.5) * 0.24, rand() ** 2 * 0.26)
        rhythm = stereo(rhythm, side, rand() * 0.35)
        rhythm += (
            stereo(double, -side, rand() * 0.28) * ((rand() < 0.45) * (0.4 + 0.6 * rand()))[:, None]
        )
        if wide:
            rhythm *= ((rand() > 0.12) * 10 ** (rand() * 0.82 - 0.60))[:, None]
        else:
            rhythm *= ((rand() > 0.07) * 10 ** (rand() * 0.77 - 0.55))[:, None]
        lead *= ((rand() > 0.035) * 1.0)[:, None]
        sources = torch.stack([lead, rhythm], 1)
        sources = torch.where(centered[:, None, None], sources.mean(2, keepdim=True), sources)
        z = spectrum(sources)
        premix = z.sum(1)
        p = bands(z.abs().square().mean(2))
        power = p.sum(1).clamp_min(1e-7)
        target = p[:, 0] / power
        weight = power.pow(0.4)
        return features(premix), target, weight / weight.mean((-2, -1), keepdim=True).clamp_min(0.001)


def train(args):
    if (args.output / WEIGHTS).exists():
        raise FileExistsError("已有模型，请选择新的训练目录")
    device = args.device
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(833)
    torch.set_num_threads(3)
    data = {s: recordings(args.guitarset, args.electric, s) for s in ("train", "validation")}
    train = Mixtures(data["train"], device)
    valid = Mixtures(data["validation"], device)
    net = LayerMask().to(device, memory_format=torch.channels_last)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "layer-split.json").write_text(
        json.dumps({s: [[p.name for p in g] for g in groups] for s, groups in data.items()}, indent=2)
    )
    val = [valid.batch(6, mono=i % 2 == 1, wide=args.wide) for i in range(8)]
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0025, total_steps=args.steps, pct_start=0.1
    )

    def run(batch):
        x, y, w = batch
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            z = net(x.contiguous(memory_format=torch.channels_last))
        return (w * F.binary_cross_entropy_with_logits(z.float(), y, reduction="none")).mean()

    best = 1e9
    start = time.monotonic()
    for i in range(1, args.steps + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        loss = run(train.batch(args.batch, wide=args.wide))
        loss.backward()
        optimizer.step()
        schedule.step()
        if i % 100 == 0 or i == args.steps or i == 1:
            net.eval()
            with torch.inference_mode():
                scores = [run(b).item() for b in val]
            print(
                i,
                round(time.monotonic() - start, 2),
                round(loss.item(), 4),
                "stereo",
                round(np.mean(scores[::2]), 4),
                "mono",
                round(np.mean(scores[1::2]), 4),
                flush=True,
            )
            if np.mean(scores) < best:
                best = np.mean(scores)
                temp = args.output / "candidate.npz"
                np.savez(temp, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
                temp.replace(args.output / WEIGHTS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("guitarset", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--electric", type=Path)
    cli.add_argument("--wide", action="store_true", help="experimental wide stereo chord augmentation")
    cli.add_argument("--steps", type=int, default=3600)
    cli.add_argument("--batch", type=int, default=10)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(cli.parse_args())
