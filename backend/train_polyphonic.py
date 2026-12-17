"""Train a dense guitar piano roll. Export only the selected validation epoch to ONNX."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from torch import nn

from .app.pipeline import polyphonic as poly
from .app.pipeline import transcribe as tr
from .benchmark import guitarset_truth
from .benchmark_attacks import distort
from .train_strings import TRAIN_PLAYERS, VALIDATION_PLAYER, recordings

_BLOCK = 128


def targets(notes, times):
    # Independent labels per pitch, not a softmax over one note per frame.
    maps = np.zeros((2, len(times), len(poly.PITCHES)), np.float32)
    for n in notes:
        col = n.pitch - poly.LOW
        if not 0 <= col < len(poly.PITCHES) or n.end < times[0] or n.start > times[-1]:
            continue
        attack = np.exp(-0.5 * ((times - n.start) / 0.018) ** 2)
        maps[0, :, col] = np.maximum(maps[0, :, col], attack)
        maps[1, (times >= n.start) & (times < n.end), col] = 1
    return maps


def samples(wav, truth, session):
    nc = tr._note_creation()
    with sf.SoundFile(wav) as src:
        for core in np.arange(0, src.frames / src.samplerate, tr._CHUNK):
            start = max(0, core - tr._CONTEXT)
            y = tr._read_segment(src, start, core + tr._CHUNK + tr._CONTEXT, poly.SR)
            output = tr._activations(y, session)
            if not output:
                continue
            times = nc.model_frames_to_time(len(output["note"]))
            x = poly.features(y, output, times, nc.MIDI_OFFSET)
            t = times + start
            labels = targets(truth.notes, t)
            keep = (t >= core) & (t < core + tr._CHUNK) & (times < len(y) / poly.SR)
            yield np.concatenate([x, labels])[:, keep, :]


def overdrive(wav, dest, variant):
    """Gain and cabinet augmentation, without changing pitch or the time base."""
    from scipy.signal import butter, sosfilt

    samples, sr = sf.read(wav, dtype="float32")
    if variant == 0:
        distort(wav, dest)
        return
    gain, low, high, bias = [(1.7, 95, 6200, 0.0), (5.0, 220, 3500, 0.16), (2.5, 130, 5100, -0.1)][
        variant - 1
    ]
    samples = sosfilt(butter(2, low, "highpass", fs=sr, output="sos"), samples, axis=0)
    x = gain * samples / max(np.sqrt(np.mean(samples**2)), 1e-6)
    driven = np.clip(x + bias, -1, 1) if variant == 2 else np.tanh(x + bias)
    cabinet = sosfilt(butter(3, min(high, sr * 0.45), fs=sr, output="sos"), driven, axis=0)
    sf.write(dest, 0.6 * cabinet, sr, subtype="FLOAT")


def dataset(root, electric, *, drive=False):
    from basic_pitch import ICASSP_2022_MODEL_PATH

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(ICASSP_2022_MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
    )
    blocks = {"train": [], "validation": []}
    names = {k: [] for k in blocks}

    def add(split, path, label):
        names[split].append(path.stem)
        truth = guitarset_truth(label)
        data = np.concatenate(list(samples(path, truth, session)), axis=1)
        # Do not let temporal convolutions cross recordings.
        data = np.pad(data, ((0, 0), (0, -data.shape[1] % _BLOCK), (0, 0)))
        blocks[split].extend(np.split(data, data.shape[1] // _BLOCK, axis=1))

    with TemporaryDirectory() as tmp:

        def driven(split, wav, label, variants):
            for variant in variants:
                path = Path(tmp) / f"{wav.stem}_drive{variant}.wav"
                overdrive(wav, path, variant)
                add(split, path, label)

        for player, wav, label in recordings(root):
            if player in TRAIN_PLAYERS:
                if drive:
                    driven("train", wav, label, (0, 1 + sum(wav.stem.encode()) % 3))
                else:
                    add("train", wav, label)
            elif player == VALIDATION_PLAYER:
                if drive:
                    driven("validation", wav, label, (0, 2))
                else:
                    add("validation", wav, label)
        if electric:
            for i in range(1, 5):
                (wav,) = electric.rglob(f"{i:02d}.wav")
                (label,) = electric.rglob(f"{i:02d}.jams")
                add("train", wav, label)
                driven("train", wav, label, range(4) if drive else (0,))
    if not all(blocks.values()):
        raise ValueError("需要 GuitarSet 02–05 训练录音及 01 验证录音")
    return (
        torch.from_numpy(np.stack(blocks["train"])),
        torch.from_numpy(np.stack(blocks["validation"])),
        names,
    )


def network(*, drive=False):
    width = 40 if drive else 24
    layers = []
    channels = poly.CHANNELS
    kernels = [((5, 3), 1), ((5, 3), 1), ((5, 1), 2), ((5, 1), 3)]
    if drive:
        kernels.append(((5, 1), 1))
    for kernel, dilation in kernels:
        layers.extend(
            [
                nn.Conv2d(
                    channels,
                    width,
                    kernel,
                    padding=(2 * dilation, kernel[1] // 2),
                    dilation=(dilation, 1),
                    bias=False,
                ),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.Dropout2d(0.08),
            ]
        )
        channels = width
    return nn.Sequential(*layers, nn.Conv2d(width, 2, 1))


def train(root, electric, dest, device, epochs, *, drive=False):
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(41)
    torch.set_num_threads(2)
    data, val, names = dataset(root, electric, drive=drive)
    print("blocks", len(data), len(val), "device", device, flush=True)
    net = network(drive=drive).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    weight = torch.tensor([16.0, 4.0], device=device).view(2, 1, 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight, reduction="none")

    def loss(batch):
        batch = batch.to(device)
        outputs = net(batch[:, :-2])
        losses = criterion(outputs, batch[:, -2:])
        if drive:
            # A real frame always has the pitch channel, including silent frames.
            valid = batch[:, 6:7, :, :1] != 0
            means = (losses * valid).sum(dim=(0, 2, 3)) / (valid.sum().clamp(min=1) * losses.shape[-1])
        else:
            means = losses.mean(dim=(0, 2, 3))
        return means[0] + 0.3 * means[1]

    best = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(data)).split(16):
            opt.zero_grad(set_to_none=True)
            loss(data[ids]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            current = sum(loss(b).item() * len(b) for b in val.split(16)) / len(val)
        print("epoch", epoch, "validation", round(current, 6), flush=True)
        if current < best:
            best, best_epoch = current, epoch
            state = copy.deepcopy(net.state_dict())
        if epoch - best_epoch >= 6:
            break
    if not best_epoch:
        raise ValueError("训练未收敛")
    net.load_state_dict(state)
    infer = nn.Sequential(net.cpu(), nn.Sigmoid()).eval()
    example = val[:1, :-2].contiguous()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / poly.NAME
        torch.onnx.export(
            infer,
            example,
            str(path),
            input_names=["guitar_v1"],
            output_names=["maps"],
            dynamic_axes={"guitar_v1": {2: "time"}, "maps": {2: "time"}},
            opset_version=17,
            dynamo=False,
        )
        session = poly.load(path)
        if session is None:
            raise ValueError("导出的模型不兼容")
        np.testing.assert_allclose(
            session.run(None, {"guitar_v1": example.numpy()})[0],
            infer(example).detach().numpy(),
            atol=1e-5,
        )
        with dest.open("xb") as f:
            f.write(path.read_bytes())
    print(
        json.dumps(
            {
                "files": names,
                "epoch": best_epoch,
                "validation_loss": best,
                "parameters": sum(p.numel() for p in net.parameters()),
                "blocks": len(data),
                "validation_blocks": len(val),
                "device": device,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guitarset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--electric", type=Path)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--drive", action="store_true", help="Train the high-gain specialist")
    args = parser.parse_args()
    if args.device == "cuda" and args.drive:
        if torch.cuda.mem_get_info()[0] < 3 * 1024**3:
            args.device = "cpu"
        else:
            torch.cuda.set_per_process_memory_fraction(0.075)
    train(args.guitarset, args.electric, args.output, args.device, args.epochs, drive=args.drive)
