"""Train a small guitar-specific classifier with player-disjoint GuitarSet splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .app.domain.score import STANDARD
from .app.pipeline import timbre
from .benchmark import guitarset_truth

TRAIN_PLAYERS = {"02", "03", "04", "05"}
VALIDATION_PLAYER = "01"
TEST_PLAYER = "00"


def recordings(root):
    labels = {p.stem: p for p in root.rglob("*.jams")}
    for wav in sorted(root.rglob("*_mic.wav"), key=lambda p: p.name):
        name = wav.name.removesuffix("_mic.wav")
        player = name.split("_")[0]
        if player not in TRAIN_PLAYERS | {VALIDATION_PLAYER, TEST_PLAYER}:
            raise ValueError(f"未知演奏者分组 {name}")
        yield player, wav, labels[name]


def dataset(root, players):
    x, y, files = [], [], []
    for player, wav, label in recordings(root):
        if player not in players:
            continue
        truth = guitarset_truth(label)
        files.append(label.stem)
        for note, vector in timbre.extract(wav, truth.notes):
            if note.string and len(truth.positions(note.pitch)) > 1:
                x.append(vector)
                y.append(note.string - 1)
    if not x:
        raise ValueError("没有可用的逐弦标注，请提供配对的 GuitarSet 录音及 JAMS 文件")
    return np.stack(x), np.array(y), files


def train(root: Path, output: Path):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    x, y, files = dataset(root, TRAIN_PLAYERS)
    val, labels, held_out = dataset(root, {VALIDATION_PLAYER})
    mean, std = x.mean(axis=0), x.std(axis=0).clip(min=1e-5)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensors(features, targets):
        frets = features[:, :1] - np.array(STANDARD)
        return tuple(
            torch.as_tensor(a, device=device)
            for a in (((features - mean) / std).clip(-5, 5), targets, (frets < 0) | (frets > 24))
        )

    inputs, targets, invalid = tensors(x, y)
    validation, expected, excluded = tensors(val, labels)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 6)).to(
        device
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    best, params, best_epoch = float("inf"), None, 0
    for epoch in range(80):
        net.train()
        for ids in torch.randperm(len(x), device=device).split(128):
            opt.zero_grad(set_to_none=True)
            logits = net(inputs[ids]).masked_fill(invalid[ids], -1e6)
            loss = nn.functional.cross_entropy(logits, targets[ids])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            out = net(validation).masked_fill(excluded, -1e6)
            error = nn.functional.cross_entropy(out, expected).item()
            if error < best:
                best, best_epoch = error, epoch
                params = [p.detach().cpu().numpy().copy() for p in net.parameters()]
            if epoch - best_epoch >= 12:
                break
    if params is None:
        raise ValueError("模型未收敛")
    w1, b1, w2, b2 = params
    meta = {
        "device": device,
        "training": files,
        "validation": held_out,
        "train_notes": len(y),
        "validation_notes": len(labels),
        "epochs": best_epoch + 1,
        "validation_loss": best,
    }
    with output.open("xb") as handle:
        np.savez_compressed(
            handle,
            version=1,
            mean=mean,
            std=std,
            w1=w1.T,
            b1=b1,
            w2=w2.T,
            b2=b2,
            metadata=json.dumps(meta),
        )
    model = timbre.load(output)
    predicted = timbre.predict(val, model).argmax(axis=1)
    print(json.dumps({**meta, "validation_accuracy": float((predicted == labels).mean())}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.directory, args.output)
