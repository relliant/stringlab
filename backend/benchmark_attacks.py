"""Compare onset recovery on paired GuitarSet and EGSet12 recordings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import soundfile as sf

from .app.domain.score import STANDARD
from .app.pipeline import attacks, overdrive, polyphonic
from .app.pipeline import transcribe as tr
from .benchmark import aggregate, evaluate, guitarset_truth, match_notes, ratio


def distort(wav, dest):
    """Reproducible synthetic overdrive. The source amp recordings have no added effects."""
    samples, sr = sf.read(wav, dtype="float32")
    rms = max(np.sqrt(np.mean(samples**2)), 1e-6)
    sf.write(dest, 0.65 * np.tanh(3 * samples / rms), sr, subtype="FLOAT")


def hard_clip(wav, dest):
    """Separate stress test, with different filtering and bias from training."""
    from scipy.signal import butter, sosfilt

    samples, sr = sf.read(wav, dtype="float32")
    high = sosfilt(butter(2, 180, "high", fs=sr, output="sos"), samples, axis=0)
    clipped = np.clip(4 * high / max(np.std(high), 1e-6) + 0.09, -1, 1)
    cabinet = sosfilt(butter(4, min(4100, sr * 0.45), fs=sr, output="sos"), clipped, axis=0)
    sf.write(dest, cabinet * 0.6, sr, subtype="FLOAT")


def categories(truth, wav):
    """Reference-side proxies, independent of both transcriptions. Subsets may overlap."""
    ordered = sorted(truth.notes, key=lambda n: n.start)
    fast = set()
    strum = set()
    energy = []
    with sf.SoundFile(wav) as source:
        for i, n in enumerate(ordered):
            if i and 0.06 <= n.start - ordered[i - 1].start <= 0.16:
                fast.add(n.id)
            chord = []
            for j in range(i, len(ordered)):
                if ordered[j].start - n.start > 0.09:
                    break
                chord.append(ordered[j])
            if len({m.string for m in chord if m.string}) >= 3:
                strum.update(m.id for m in chord)
            y = tr._read_segment(source, n.start, n.start + 0.07, tr._SR)
            kernel = tr._partials(n.pitch)
            segment = np.pad(y, (0, kernel.shape[1]))[: kernel.shape[1]]
            energy.append(float(np.linalg.norm(kernel @ segment)))
    weak = {n.id for n, _ in sorted(zip(ordered, energy), key=lambda p: p[1])[: len(ordered) // 4]}
    return {"fast": fast, "weak": weak, "strum": strum}


def _predict(wav, tuning, enabled, *, dense=False, drive=False):
    score = tr.analyze(
        wav,
        wav,
        title="benchmark",
        mode="auto",
        tuning=tuning,
        capo=0,
        bpm=None,
        meter=4,
        offset=None,
        progress=lambda *_: None,
        attack_model=drive or dense or enabled,
        polyphonic_model=drive or (dense and enabled),
        drive_model=drive and enabled,
    )
    if (drive or (dense and enabled)) and any(
        "多音模型" in w or "失真模型" in w for w in score.warnings
    ):
        raise ValueError("多音转录回退，无法对照")
    return score


def pedal_tones(directory, *, dense=False, drive=False):
    """EGFxSet single tones have a known pitch but no per-attack timestamps."""
    if attacks.load() is None:
        raise ValueError("请先安装起音复核权重")
    results = {}
    for split, frets in (("development", (0, 5)), ("held_out", (12, 17))):
        rows = {}
        for fret in frets:
            for string, open_pitch in enumerate(STANDARD, 1):
                name = f"{string}-{fret}.wav"
                (wav,) = directory.rglob(name)
                target = open_pitch + fret
                row = {"target": target}
                for key, enabled in (("before", False), ("after", True)):
                    notes = _predict(wav, STANDARD, enabled, dense=dense, drive=drive).notes
                    found = sum(n.pitch == target for n in notes)
                    row[key] = {
                        "pitch_present": int(found > 0),
                        "extra_same_pitch": max(0, found - 1),
                        "other_pitches": len(notes) - found,
                    }
                rows[name] = row
        totals = {
            key: {
                metric: sum(row[key][metric] for row in rows.values())
                for metric in ("pitch_present", "extra_same_pitch", "other_pitches")
            }
            for key in ("before", "after")
        }
        results[split] = {"tones": len(rows), "totals": totals, "recordings": rows}
    return results


def compare(wav, label, *, dense=False, drive=False):
    truth = guitarset_truth(label)
    subsets = categories(truth, wav)

    def measure(enabled):
        start = perf_counter()
        score = _predict(wav, truth.tuning, enabled, dense=dense, drive=drive)
        elapsed = perf_counter() - start
        pairs, _, _ = match_notes(truth, score)
        ids = {n.id for n, _ in pairs}
        result = aggregate([evaluate(truth, score)])
        result["wall_time_s"] = round(elapsed, 3)
        for key, subset in subsets.items():
            result[key] = {"hits": len(subset & ids), "total": len(subset)}
        return result

    return {"before": measure(False), "after": measure(True)}


def pooled(rows):
    def report(key):
        entries = [row[key] for row in rows]
        result = aggregate(entries)
        result["wall_time_s"] = round(sum(e["wall_time_s"] for e in entries), 3)
        for category in ("fast", "weak", "strum"):
            hits = sum(row[category]["hits"] for row in entries)
            total = sum(row[category]["total"] for row in entries)
            result[category] = {"hits": hits, "total": total, "recall": ratio(hits, total)}
        return result

    return {key: report(key) for key in ("before", "after")}


def run(guitarset, electric, names, *, dense=False, drive=False):
    if attacks.load() is None:
        raise ValueError("请先安装起音复核权重")
    groups = {}
    if guitarset:
        labels = {p.stem: p for p in guitarset.rglob("*.jams")}
        acoustic = {}
        for wav in sorted(guitarset.rglob("00_*_mic.wav")):
            name = wav.name.removesuffix("_mic.wav")
            if names and name not in names:
                continue
            if name in acoustic or name not in labels:
                raise ValueError(f"录音重复或缺少标注 {name}")
            acoustic[name] = compare(wav, labels[name], dense=dense, drive=drive)
        if not acoustic or (names and set(names) != set(acoustic)):
            raise ValueError("缺少指定的 GuitarSet 录音")
        groups["acoustic"] = acoustic
    if electric:
        groups["electric"] = {}
        groups["distorted"] = {}
        if drive:
            groups["hard_clip"] = {}
        with TemporaryDirectory() as tmp:
            for i in range(5, 13):
                (wav,) = electric.rglob(f"{i:02d}.wav")
                (label,) = electric.rglob(f"{i:02d}.jams")
                groups["electric"][wav.stem] = compare(wav, label, dense=dense, drive=drive)
                processed = Path(tmp) / f"drive{i}.wav"
                distort(wav, processed)
                groups["distorted"][wav.stem] = compare(processed, label, dense=dense, drive=drive)
                if drive:
                    hard = Path(tmp) / f"hard{i}.wav"
                    hard_clip(wav, hard)
                    groups["hard_clip"][wav.stem] = compare(hard, label, drive=True)
    if not groups:
        raise ValueError("请指定 GuitarSet 或 EGSet12 目录")
    totals = {key: pooled(list(rows.values())) for key, rows in groups.items()}
    totals["original_recordings"] = pooled(
        [
            row
            for key, rows in groups.items()
            if key in ("electric", "acoustic")
            for row in rows.values()
        ]
    )
    return {"totals": totals, "recordings": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guitarset", type=Path)
    parser.add_argument("--electric", type=Path)
    parser.add_argument("--only", nargs="+", help="GuitarSet recording names without _mic.wav")
    parser.add_argument("--rat-bridge", type=Path, help="EGFxSet RAT/Bridge single-tone directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--drive", action="store_true", help="Toggle only the high-gain network")
    modes.add_argument(
        "--polyphonic",
        action="store_true",
        help="Compare dense guitar model off/on with attack review enabled in both",
    )
    args = parser.parse_args()
    if args.drive and overdrive.load() is None:
        parser.error("请先安装失真转录权重")
    if (args.polyphonic or args.drive) and polyphonic.load() is None:
        parser.error("请先安装多音转录权重")
    if not (args.electric or args.guitarset or args.rat_bridge):
        parser.error("provide --guitarset, --electric or --rat-bridge")
    report = (
        run(args.guitarset, args.electric, args.only, dense=args.polyphonic, drive=args.drive)
        if args.guitarset or args.electric
        else {}
    )
    if args.rat_bridge:
        report["isolated_rat_tones"] = pedal_tones(
            args.rat_bridge, dense=args.polyphonic, drive=args.drive
        )
    report["comparison"] = "drive" if args.drive else "polyphonic" if args.polyphonic else "attack"
    print(json.dumps(report, indent=2))
