"""Persist complete, sample-aligned stems independently of the disposable WAV cache."""

import hashlib
import json
import shutil
import tempfile
from contextlib import ExitStack
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf

from .. import store

NAME = "5c90dfd2-34c22ccb.th"
SHA = "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + NAME
LAYER_NAME = "guitar_layers.npz"
LAYER_SHA = "9ed76904dfb9feea0727d5f0ec769e7318976b22f7d130846dde4395096d30e4"
MONO_NAME = "guitar_mono.npz"
MONO_SHA = "4e696fa5df13fae38f635eea0eb3eadd59f49313a1624ebf303359bb5d6db1c9"
TRACKING_NAME = "guitar_tracking.npz"
TRACKING_SHA = "1752661b93faad3d88291437702978c0f79c85fd94a4642b0126ed1c447d50f4"
SOURCES = ("guitar", "vocals", "bass", "drums", "piano", "other")
LAYERS = ("lead", "overdub", "backing")
RATE = 44100
MISSING = "主奏与叠录模型缺失或校验失败，仅提供六条乐器轨。"


def weights():
    folder = store.DATA / "weights"
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / NAME
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / NAME
            with urlopen(URL, timeout=90) as src, part.open("wb") as out:
                shutil.copyfileobj(src, out)
            if hashlib.sha256(part.read_bytes()).hexdigest() != SHA:
                raise ValueError("下载的六轨模型校验失败")
            part.replace(dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != SHA:
        raise ValueError("六轨模型缓存损坏，请清理损坏的权重后重试")
    return dest


def _verified(name, sha):
    try:
        path = store.DATA / "weights" / name
        return find_spec("torch") is not None and hashlib.sha256(path.read_bytes()).hexdigest() == sha
    except OSError:
        return False


def layer_available():
    return _verified(LAYER_NAME, LAYER_SHA)


def mono_available():
    return _verified(MONO_NAME, MONO_SHA)


def tracking_available():
    return _verified(TRACKING_NAME, TRACKING_SHA)


def _demucs(wav, dest, progress):
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.states import load_model
    except ImportError as e:
        raise ValueError("分轨依赖未安装，请运行 uv sync --extra separation") from e
    progress(0.02, "载入六轨分离模型")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_model(torch.load(weights(), map_location="cpu", weights_only=False)).eval().to(device)
    if set(net.sources) != set(SOURCES):
        raise ValueError("六轨模型声部不匹配")
    with torch.inference_mode(), sf.SoundFile(wav) as inp, ExitStack() as files:
        outputs = [
            files.enter_context(sf.SoundFile(dest / f"{name}.flac", "w", RATE, 2, subtype="PCM_24"))
            for name in net.sources
        ]
        for start in range(0, len(inp), RATE * 60):
            progress(0.05 + 0.59 * start / len(inp), f"分离吉他、人声与其他乐器 · {device.upper()}")
            first = max(0, start - RATE * 2)
            stop = min(len(inp), start + RATE * 60)
            inp.seek(first)
            buf = inp.read(stop - first + RATE * 2, dtype="float32", always_2d=True)
            mix = torch.from_numpy(buf.T.copy()).to(device)
            mono = mix.mean(0)
            mean, std = mono.mean(), mono.std(unbiased=False).clamp_min(1e-6)
            stems = apply_model(
                net, ((mix - mean) / std)[None], shifts=0, split=True, overlap=0.25, device=device
            )
            for stem, output in zip(stems[0], outputs, strict=True):
                data = (stem[:, start - first : stop - first] * std).T.cpu().numpy()
                if not np.isfinite(data).all():
                    raise ValueError("分轨模型输出异常")
                output.write(np.clip(data, -1, 1))


def _layers(wav, dest, progress, *, mono_model=None, tracking_model=None):
    from . import guitar_layers

    lead = dest / "lead.flac"
    guitar = wav.parent.parent / "stems" / "guitar.flac"
    guitar_layers.split(
        guitar,
        lead,
        dest / "overdub.flac",
        store.DATA / "weights" / LAYER_NAME,
        lambda t: progress(0.65 + 0.26 * t, "区分主奏与叠录吉他"),
        mono_model=mono_model,
        tracking_model=tracking_model,
    )
    progress(0.92, "生成去主奏练习伴奏")
    # Keep the rest of the original mix including sources Demucs did not model.
    energy = np.zeros(5)
    peak = 1.0
    with sf.SoundFile(wav) as mix, sf.SoundFile(lead) as main, sf.SoundFile(guitar) as bus:
        for x in mix.blocks(RATE * 10):
            a, g = main.read(len(x)), bus.read(len(x))
            peak = max(peak, float(np.max(np.abs(x - a))))
            for i, y in enumerate((x, g, a, g - a, g[:, 0] - g[:, 1])):
                energy[i] += np.sum(y * y)
        mix.seek(0)
        main.seek(0)
        with sf.SoundFile(dest / "backing.flac", "w", RATE, 2, subtype="PCM_24") as out:
            for x in mix.blocks(RATE * 10):
                out.write((x - main.read(len(x))) / peak)
        original, full, foreground, residual, side = energy
        if full < max(len(mix) * 2 * 0.003**2, original * 0.03**2):
            return ["吉他信号很弱，分轨可能主要是其他乐器残留。"]
        if side < full * 0.005:
            method = "已按音色与起音区分声部" if mono_model else "同声像模型不可用，已用基础模型分离"
            return [f"吉他左右声道接近，{method}，建议对照合并吉他。"]
        if min(foreground, residual) < full * 0.01:
            return ["其中一条吉他轨很弱，原录音可能只有一把吉他。"]
    return []


def _cached(directory, names, version, frames=None):
    # Only names from the fixed lists above may ever become media URLs.
    try:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if manifest["version"] != version or (frames is not None and manifest["frames"] != frames):
            return {}, []
        files = {name: directory / f"{name}.flac" for name in names}
        if any(path.stat().st_size != manifest["sizes"][key] for key, path in files.items()):
            return {}, []
        return files, manifest["warnings"]
    except (OSError, ValueError, TypeError, KeyError):
        return {}, []


BASE_VERSION = f"demucs-v1-{SHA}"
LAYER_VERSION = f"{BASE_VERSION}-layers-v1-{LAYER_SHA}"


MONO_VERSION = f"{LAYER_VERSION}-adaptive-v1-{MONO_SHA}"
TRACKING_VERSION = f"{MONO_VERSION}-tracking-v1-{TRACKING_SHA}"


def _cached_layers(folder, base, frames=None, *, upgrade=False):
    # Keep completed exports readable without any installed models. Only
    # rerun a lower-quality pass if all its successor's weights are present.
    stamp = base["guitar"].stat().st_mtime_ns
    for model in (TRACKING_VERSION, MONO_VERSION, LAYER_VERSION):
        version = f"{model}-{stamp}"
        layers, warnings = _cached(folder / "layers", LAYERS, version, frames)
        if layers:
            return layers, warnings, None
        if not upgrade:
            continue
        weights = store.DATA / "weights"
        if model == TRACKING_VERSION:
            if not (tracking_available() and mono_available() and layer_available()):
                continue
            builder = partial(
                _layers, mono_model=weights / MONO_NAME, tracking_model=weights / TRACKING_NAME
            )
        elif model == MONO_VERSION:
            if not (mono_available() and layer_available()):
                continue
            builder = partial(_layers, mono_model=weights / MONO_NAME)
        else:
            if not layer_available():
                continue
            builder = _layers
        return {}, [], (version, builder)
    return {}, [MISSING] if not layer_available() else [], None


def available(folder):
    base, _ = _cached(folder / "stems", SOURCES, BASE_VERSION)
    if not base:
        return {}, []
    try:
        layers, warnings, _ = _cached_layers(folder, base)
    except FileNotFoundError:
        return {}, []
    return {path.name: path for path in (*base.values(), *layers.values())}, warnings


def cleanup(folder):
    # The queue supervisor also runs this after killing an interrupted child.
    shutil.rmtree(folder / "cache" / "building-stems", ignore_errors=True)


def _publish(wav, name, names, version, frames, build, progress):
    folder = wav.parent.parent
    target = folder / name
    stage = wav.parent / "building-stems"
    store.space(folder, int(frames * 6.1 * len(names)) + 1024**2)
    cleanup(folder)
    stage.mkdir()
    try:
        warnings = build(wav, stage, progress) or []
        sizes = {}
        for key in names:
            path = stage / f"{key}.flac"
            info = sf.info(path)
            if (info.frames, info.samplerate, info.channels) != (frames, RATE, 2):
                raise ValueError("音轨长度或声道不一致，请重新分轨")
            sizes[key] = path.stat().st_size
        manifest = {"version": version, "frames": frames, "sizes": sizes, "warnings": warnings}
        (stage / "manifest.json").write_text(json.dumps(manifest))
        progress(0.64 if name == "stems" else 0.99, "校验音轨长度与声道")
        # Only replace a stale or incomplete bundle after its replacement passed validation.
        if target.exists():
            shutil.rmtree(target)
        stage.rename(target)
        return {key: target / f"{key}.flac" for key in names}, warnings
    finally:
        cleanup(folder)


def separate(wav: Path, progress):
    info = sf.info(wav)
    if info.frames == 0 or info.samplerate != RATE or info.channels != 2:
        raise ValueError("需要非空的 44.1 kHz 双声道音频")
    folder = wav.parent.parent
    base, _ = _cached(folder / "stems", SOURCES, BASE_VERSION, info.frames)
    if not base:
        base, _ = _publish(wav, "stems", SOURCES, BASE_VERSION, info.frames, _demucs, progress)
    layers, warnings, upgrade = _cached_layers(folder, base, info.frames, upgrade=True)
    if upgrade is not None:
        version, builder = upgrade
        layers, warnings = _publish(wav, "layers", LAYERS, version, info.frames, builder, progress)
    progress(1.0, "分轨就绪")
    return base | layers, warnings
