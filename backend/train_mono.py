"""Train a guitar melody mask when both sources share a stereo position."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .app.pipeline.guitar_layers import HOP, LayerMask, bands, load, mono_features, spectrum
from .train_layers import Mixtures, recordings


def paired_takes(groups):
    """Match the same arrangement, tempo and key, independently of player."""
    solos, rhythm = groups
    return [
        (i, j)
        for i, a in enumerate(solos)
        for j, b in enumerate(rhythm)
        if a.name[3:].replace("_solo_", "_comp_") == b.name[3:]
    ]


def batch(bank, n, frames=160, *, augment=False, drive=False, pairs=None, acoustic=False):
    device = bank.device

    def rand():
        return torch.rand(n, 1, device=device)

    length = HOP * frames - 1
    t = torch.arange(length, device=device)[None, :]

    if pairs is not None:
        ids = pairs[torch.randint(len(pairs), (n,), device=device)]
        speed = 0.86 + 0.28 * rand()
        span = torch.stack(
            [bounds[ids[:, k] + 1] - bounds[ids[:, k]] for k, (_, bounds) in enumerate(bank.banks)]
        ).amin(0)[:, None]
        start = (rand() * (span - speed * length - 2)).floor()
        signals = []
        for k, (audio, bounds) in enumerate(bank.banks):
            pos = t * speed
            ix = bounds[ids[:, k], None] + (start + pos.floor()).long()
            y = torch.lerp(audio[ix], audio[ix + 1], pos.frac())
            y = y - y.mean(-1, keepdim=True)
            signals.append(y / y.square().mean(-1, keepdim=True).sqrt().clamp_min(0.0001))
        lead, back = signals
        return targets(lead, back * 10 ** (rand() * 0.45 - 0.22), augment)

    def source(kind):
        audio, bounds = bank.banks[kind]
        ids = torch.randint(len(bounds) - 1, (n,), device=device)
        begin = bounds[ids, None]
        span = bounds[ids + 1, None] - begin
        speed = 0.88 + rand() * 0.28
        start = begin + (rand() * (span - speed * length - 2)).floor()
        pos = t * speed
        ix = (pos.floor() + start).long()
        y = torch.lerp(audio[ix], audio[ix + 1], pos.frac())

        def normalize(x):
            return x / (x.square().mean(-1, keepdim=True).sqrt().clamp_min(0.0001))

        gain = rand() * 1.30 - 1.65 if acoustic else rand() * 1.55 - 1.03
        y = torch.tanh(normalize(y) * 10**gain)
        y = y - y.mean(-1, keepdim=True)
        delay = torch.where(rand() < 0.6, rand() * 23, rand() * 1700 + 100).long()
        y = y + (0.6 * rand() - 0.3) * (rand() < 0.55) * torch.gather(y, 1, (t - delay).clamp_min(0))
        return normalize(y)

    lead = source(0) * (rand() > 0.03)
    if drive:
        # Approximate pedal clipping plus tone filtering. Allow chords and
        # double stops on the distorted guitar, independently of the backing.
        performance = torch.where(rand() < 0.36, source(1), lead)
        driven = torch.tanh(performance * (3 + 26 * rand()))
        driven = driven - driven.mean(-1, keepdim=True)
        filtered = F.avg_pool1d(driven[:, None], 7, 1, 3).squeeze(1)
        driven = torch.lerp(driven, filtered, 0.15 + rand() * 0.8)
        driven = driven / driven.square().mean(-1, keepdim=True).sqrt().clamp_min(0.01)
        lead = torch.where(rand() < 0.65, driven, lead)
    solo_probability = 0.23 if augment else 0.09
    back = source(1) * ((rand() > solo_probability) * 10 ** (rand() * 0.61 - 0.34))
    return targets(lead, back, augment)


def targets(lead, back, augment):
    device, n = lead.device, len(lead)
    z = spectrum(torch.stack([lead, back], 1))
    if augment:
        # Random broad EQ makes microphone and amplifier coloration less predictive.
        response = torch.randn(n, 2, 12, device=device) * 0.4
        response = F.interpolate(response, size=z.size(-2), mode="linear").exp()
        z = z * response[..., None]
    mix = z.sum(1)
    parts = bands(z.abs().square())
    total = parts.sum(1).clamp_min(1e-7)
    target = parts[:, 0] / total
    weight = total.pow(0.55)
    return mono_features(mix), target, weight / weight.mean((-2, -1), keepdim=True).clamp_min(1.0e-7)


def train(args):
    device = args.device
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    data = {s: recordings(args.guitarset, args.electric, s) for s in ("train", "validation")}
    train_bank = Mixtures(data["train"], device)
    valid = Mixtures(data["validation"], device)
    net = load(args.initial) if args.initial else LayerMask()
    if not isinstance(net, LayerMask):
        raise TypeError("请用单个网络初始化训练，不能使用已打包的追踪模型")
    frames = 160
    if args.tracking:
        frames = 448 if args.acoustic else 320
        pairs = torch.tensor(paired_takes(data["train"]), device=device)
        if not len(pairs):
            raise ValueError("声部追踪训练需要同曲同速的吉他独奏和伴奏")
        if net.memory is None:
            from .app.pipeline.guitar_layers import VoiceMemory

            net.memory = VoiceMemory(net.down[3][0].out_channels)
    # A negative crop range can silently sample the preceding take from the
    # concatenated bank. Include the fastest augmentation and interpolation.
    for bank in (train_bank, valid):
        for _, bounds in bank.banks:
            if bounds.diff().min().item() < (HOP * frames - 1) * 1.16 + 2:
                raise ValueError("录音过短，无法在同一条录音内采样完整变速窗口")
    net = net.to(device, memory_format=torch.channels_last)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "split.json").write_text(
        json.dumps({s: [[p.name for p in g] for g in groups] for s, groups in data.items()}, indent=2)
    )
    val = [
        batch(
            valid,
            6,
            frames,
            drive=args.drive and (not args.tracking or i % 2 == 0),
            acoustic=args.acoustic,
        )
        for i in range(12)
    ]
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0007 if args.initial else 0.0025, total_steps=args.steps, pct_start=0.1
    )

    def loss(data):
        x, y, w = data
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = net(x.contiguous(memory_format=torch.channels_last))
        return (w * F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")).mean()

    best = 1e9
    for i in range(1, args.steps + 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        paired = args.tracking and i % 5 in ((1,) if args.acoustic else (1, 2))
        v = loss(
            batch(
                train_bank,
                args.batch,
                frames,
                augment=args.augment or (paired and i % 2 == 0),
                drive=args.drive and (not args.tracking or i % 5 != 3),
                pairs=pairs if paired else None,
                acoustic=args.acoustic,
            )
        )
        v.backward()
        optimizer.step()
        schedule.step()
        if i % 200 == 0 or i == args.steps or i == 1:
            net.eval()
            with torch.inference_mode():
                score = np.mean([loss(b).item() for b in val])
            print(i, round(v.item(), 4), round(score, 4), flush=True)
            if score < best:
                best = score
                temp = args.output / "candidate.npz"
                np.savez(temp, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
                temp.replace(args.output / "guitar_mono.npz")
    if args.pair_with:
        pack_tracking(
            args.pair_with, args.output / "guitar_mono.npz", args.output / "guitar_tracking.npz"
        )


def pack_tracking(short, long, output):
    from .app.pipeline.guitar_layers import TrackingMask

    model = TrackingMask([load(short), load(long)])
    if not all(isinstance(net, LayerMask) and net.memory is not None for net in model):
        raise ValueError("请提供两个带有声部追踪层的权重")
    with output.open("xb") as f:
        np.savez(f, **{k: v.numpy() for k, v in model.state_dict().items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guitarset", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--electric", type=Path)
    cli.add_argument("--steps", type=int, default=6400)
    cli.add_argument("--batch", type=int, default=10)
    cli.add_argument("--seed", type=int, default=941)
    cli.add_argument("--augment", action="store_true")
    cli.add_argument("--initial", type=Path)
    cli.add_argument("--drive", action="store_true")
    cli.add_argument(
        "--tracking", action="store_true", help="Train temporal attention on matched takes"
    )
    cli.add_argument("--acoustic", action="store_true", help="Use longer context with gentler clipping")
    cli.add_argument("--pair-with", type=Path, help="Pack with a shorter-window tracking model")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    if (args.acoustic or args.pair_with) and not args.tracking:
        cli.error("--acoustic and --pair-with require --tracking")
    train(args)
