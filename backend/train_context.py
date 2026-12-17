"""Train a contextual string classifier. The test player and EGSet12 05–12 stay excluded."""

import argparse
import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from .app.domain.score import STANDARD
from .app.pipeline import string_context as context
from .app.pipeline import timbre
from .benchmark import guitarset_truth
from .train_polyphonic import overdrive
from .train_strings import TRAIN_PLAYERS, VALIDATION_PLAYER, recordings


def dataset(root, electric):
    train, val = [], []
    rng = np.random.default_rng(5)
    with TemporaryDirectory() as tmp:

        def add(group, wav, label, variants):
            truth = guitarset_truth(label)
            for variant in variants:
                path = wav
                if variant is not None:
                    path = Path(tmp) / "driven.wav"
                    overdrive(wav, path, variant)
                rows = list(timbre.extract(path, truth.notes))
                if not rows:
                    continue
                for subset in (
                    [rows, [row for row in rows if rng.random() > 0.23]] if group is train else [rows]
                ):
                    if not subset:
                        continue
                    notes, x = context.features(subset)
                    y = np.array([n.string - 1 for n in notes])
                    group.append((x, y))

        for player, wav, label in recordings(root):
            if player in TRAIN_PLAYERS:
                add(train, wav, label, [None, sum(wav.stem.encode()) % 4])
            elif player == VALIDATION_PLAYER:
                add(val, wav, label, [None, 0])
        for i in range(1, 5):
            (wav,) = electric.rglob(f"{i:02d}.wav")
            (label,) = electric.rglob(f"{i:02d}.jams")
            add(train, wav, label, [None, 0, 1, 2, 3])
    return train, val


class Network(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("mean", torch.from_numpy(x.mean(0)))
        self.register_buffer("scale", torch.from_numpy(x.std(0).clip(min=1e-4)))
        self.net = nn.Sequential(
            nn.Conv1d(context.WIDTH, 80, 1),
            nn.BatchNorm1d(80),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Conv1d(80, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Conv1d(64, 48, 5, padding=2),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Conv1d(48, 6, 1),
        )

    def forward(self, x):
        z = ((x - self.mean) / self.scale).clamp(-5, 5)
        return self.net(z.transpose(1, 2)).transpose(1, 2)


def batches(rows, mean):
    xs, ys = [], []
    size = 64
    for x, y in rows:
        for i in range(0, len(x), size):
            piece = x[i : i + size]
            part = np.tile(mean, (size, 1))
            part[: len(piece)] = piece
            xs.append(part)
            ys.append(np.pad(y[i : i + size], (0, size - len(piece)), constant_values=-100))
    inputs = torch.from_numpy(np.stack(xs))
    frets = inputs[:, :, :1] - torch.tensor(STANDARD)
    return inputs, torch.from_numpy(np.stack(ys)), (frets < 0) | (frets > 24)


def fit(train, val, seed):
    torch.manual_seed(seed)
    net = Network(np.concatenate([x for x, y in train]))
    x, y, mask = batches(train, net.mean.numpy())
    valid, truth, invalid = batches(val, net.mean.numpy())
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    best = float("inf")
    for epoch in range(70):
        net.train()
        for ids in torch.randperm(len(x)).split(16):
            opt.zero_grad(set_to_none=True)
            logits = net(x[ids]).masked_fill(mask[ids], -1e6)
            loss = nn.functional.cross_entropy(logits.transpose(1, 2), y[ids])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            logits = net(valid).masked_fill(invalid, -1e6)
            loss = nn.functional.cross_entropy(logits.transpose(1, 2), truth).item()
            if loss < best:
                best, chosen, model = loss, epoch, copy.deepcopy(net)
                acc = (logits.argmax(2) == truth).sum() / (truth != -100).sum()
            if epoch - chosen >= 10:
                break
    print("seed", seed, "epoch", chosen + 1, "loss", best, "accuracy", float(acc), flush=True)
    return model


class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([model(x) for model in self.models]).mean(0)


def train_model(root, electric, dest):
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    train, val = dataset(root, electric)
    print(
        "training / validation attacks",
        *[sum(len(y) for x, y in rows) for rows in (train, val)],
        flush=True,
    )
    net = Ensemble([fit(train, val, i) for i in (17, 47, 83)]).eval()
    x = val[0][0]
    example = torch.from_numpy(x[None])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / context.NAME
        torch.onnx.export(
            net,
            example,
            str(path),
            input_names=["attacks"],
            output_names=["logits"],
            dynamic_axes={"attacks": {1: "notes"}, "logits": {1: "notes"}},
            opset_version=17,
            dynamo=False,
        )
        model = context.load(path)
        if model is None:
            raise ValueError("琴弦模型接口校验失败")
        for n in (1, 8, len(x)):
            np.testing.assert_allclose(
                model.run(None, {"attacks": x[None, :n]})[0],
                net(example[:, :n]).detach().numpy(),
                atol=1e-5,
            )
        with dest.open("xb") as handle:
            handle.write(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guitarset", type=Path)
    parser.add_argument("electric", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train_model(args.guitarset, args.electric, args.output)
