"""Train a small onset validator. Reserve GuitarSet 00 and EGSet12 05–12 for testing."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from torch import nn

from .app.pipeline import attacks
from .app.pipeline import transcribe as tr
from .benchmark import guitarset_truth
from .benchmark_attacks import distort
from .train_strings import TRAIN_PLAYERS, VALIDATION_PLAYER, recordings


def samples(wav, truth, session):
    nc = tr._note_creation()
    with sf.SoundFile(wav) as source:
        duration = source.frames / source.samplerate
        for core in np.arange(0, duration, tr._CHUNK):
            start = max(0, core - tr._CONTEXT)
            y = tr._read_segment(source, start, core + tr._CHUNK + tr._CONTEXT, tr._SR)
            output = tr._activations(y, session)
            if not output:
                continue
            times = nc.model_frames_to_time(len(output["note"]))
            rows, cols, x = attacks.candidates(y, output, times, nc.MIDI_OFFSET)
            if x is None:
                continue
            t = times[rows] + start
            keep = (t >= core) & (t < core + tr._CHUNK)
            labels = np.zeros(len(rows), np.float32)
            for note in truth.notes:
                # At most one positive per reference attack, even in a decay.
                near = np.flatnonzero(
                    (cols + nc.MIDI_OFFSET == note.pitch) & (abs(t - note.start) <= 0.05)
                )
                if len(near):
                    best = near[
                        np.argmax(
                            output["onset"][rows[near], cols[near]] - 3 * abs(t[near] - note.start)
                        )
                    ]
                    labels[best] = 1
            yield x[keep], labels[keep]


def dataset(root, electric):
    from basic_pitch import ICASSP_2022_MODEL_PATH

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(ICASSP_2022_MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
    )
    train = []
    validation = []
    files = []
    for player, wav, label in recordings(root):
        if player not in TRAIN_PLAYERS | {VALIDATION_PLAYER}:
            continue
        group = validation if player == VALIDATION_PLAYER else train
        group.extend(samples(wav, guitarset_truth(label), session))
        if player in TRAIN_PLAYERS:
            files.append(label.stem)
    with TemporaryDirectory() as tmp:
        for i in range(1, 5):
            (wav,) = electric.rglob(f"{i:02d}.wav")
            (label,) = electric.rglob(f"{i:02d}.jams")
            truth = guitarset_truth(label)
            processed = Path(tmp) / f"drive{i}.wav"
            distort(wav, processed)
            for src in (wav, processed):
                train.extend(samples(src, truth, session))
                files.append(src.name)
    return train, validation, files


def fit(train, validation, files, dest):
    torch.manual_seed(13)
    torch.set_num_threads(2)
    x, y = map(np.concatenate, zip(*train))
    v, z = map(np.concatenate, zip(*validation))
    mean = x.mean(0)
    std = x.std(0).clip(min=1e-5)

    def normalize(x):
        return torch.from_numpy(((x - mean) / std).clip(-5, 5))

    xt, vt = normalize(x), normalize(v)
    yt, zt = torch.from_numpy(y), torch.from_numpy(z)
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Dropout(0.18), nn.Linear(48, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss()
    best = float("inf")
    epoch_best = 0
    for epoch in range(45):
        net.train()
        for ix in torch.randperm(len(x)).split(256):
            opt.zero_grad(set_to_none=True)
            loss(net(xt[ix])[:, 0], yt[ix]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            current = loss(net(vt)[:, 0], zt).item()
            if current < best:
                best = current
                epoch_best = epoch
                params = {
                    k: p.detach().numpy().T.copy()
                    for k, p in zip(("w1", "b1", "w2", "b2"), net.parameters())
                }
            if epoch - epoch_best >= 7:
                break
    info = {
        "files": files,
        "train": len(y),
        "positives": int(y.sum()),
        "validation": len(z),
        "loss": best,
        "epoch": epoch_best + 1,
    }
    with dest.open("xb") as f:
        np.savez_compressed(f, version=1, mean=mean, std=std, **params, metadata=json.dumps(info))
    print(json.dumps(info))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("guitarset", type=Path)
    cli.add_argument("electric", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    fit(*dataset(args.guitarset, args.electric), args.output)
