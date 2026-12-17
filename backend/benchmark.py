"""Offline transcription evaluation against a reference Score JSON or the bundled synthesis."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .app.demo import study
from .app.domain.score import Chord, Note, Score
from .app.pipeline.transcribe import analyze


def _note_metrics(reference_notes, detected_notes, hits, labeled, correct, repeats, repeat_hits):
    return {
        "reference_notes": reference_notes,
        "detected_notes": detected_notes,
        "hits": hits,
        "false_positives": detected_notes - hits,
        "false_negatives": reference_notes - hits,
        "precision": ratio(hits, detected_notes),
        "recall": ratio(hits, reference_notes),
        "pitch_onset_f1_50ms": ratio(2 * hits, reference_notes + detected_notes),
        "matched_labeled_notes": labeled,
        "correct_positions": correct,
        "string_fret_accuracy_when_matched": ratio(correct, labeled),
        "repeated_notes": repeats,
        "repeated_hits": repeat_hits,
        "repeated_recall": ratio(repeat_hits, repeats),
    }


def ratio(a, b):
    return round(a / b, 4) if b else None


def aggregate(rows):
    """Pool counts only after matching each recording on its own timeline."""
    keys = (
        "reference_notes",
        "detected_notes",
        "hits",
        "matched_labeled_notes",
        "correct_positions",
        "repeated_notes",
        "repeated_hits",
    )
    totals = dict.fromkeys(keys, 0)
    for row in rows:
        for key in keys:
            totals[key] += row[key]
    return _note_metrics(*totals.values())


def match_notes(truth, prediction, tolerance=0.05):
    """One-to-one pitch + onset matching, independent of the proposed fret position."""
    by_pitch = defaultdict(list)
    for item in sorted(prediction.notes, key=lambda x: x.start):
        if item.technique != "dead":
            by_pitch[item.pitch].append(item)
    index = defaultdict(int)
    pairs = []
    previous = {}
    repeats = repeat_hits = 0
    for n in sorted(truth.notes, key=lambda x: x.start):
        if n.technique == "dead":
            continue
        # Count a re-pluck only on the same labeled string and pitch.
        key = (n.string, n.pitch)
        repeated = n.string is not None and 0 < n.start - previous.get(key, -1) <= 0.4
        previous[key] = n.start
        repeats += repeated
        seq = by_pitch[n.pitch]
        i = index[n.pitch]
        while i < len(seq) and seq[i].start < n.start - tolerance:
            i += 1
        if i < len(seq) and seq[i].start <= n.start + tolerance:
            pairs.append((n, seq[i]))
            repeat_hits += repeated
            i += 1
        index[n.pitch] = i
    return pairs, repeats, repeat_hits


def evaluate(truth, prediction, tolerance=0.05):
    truth = truth.model_copy(update={"notes": [n for n in truth.notes if n.technique != "dead"]})
    prediction = prediction.model_copy(
        update={"notes": [n for n in prediction.notes if n.technique != "dead"]}
    )
    pairs, repeats, repeat_hits = match_notes(truth, prediction, tolerance)
    labeled = [(a, b) for a, b in pairs if a.string]

    def chord_track(score):
        result = np.full(len(times), "", dtype=object)
        end = len(times)
        for c in sorted(score.chords, key=lambda item: item.beat, reverse=True):
            i = int(c.beat)
            if i + 1 < len(score.beats):
                sec = float(np.interp(c.beat, [i, i + 1], score.beats[i : i + 2]))
            elif score.beats:
                sec = score.beats[-1] + (c.beat - len(score.beats) + 1) * 60 / score.bpm
            else:
                sec = c.beat * 60 / score.bpm
            start = int(np.searchsorted(times, sec))
            result[start:end] = c.name
            end = start
        return result

    times = np.arange(0, truth.duration, 0.05)
    ref = chord_track(truth)
    pred = chord_track(prediction)
    true_effects = sum(a.technique is not None and a.technique == b.technique for a, b in pairs)
    return {
        **_note_metrics(
            len(truth.notes),
            len(prediction.notes),
            len(pairs),
            len(labeled),
            sum((a.string, a.fret) == (b.string, b.fret) for a, b in labeled),
            repeats,
            repeat_hits,
        ),
        "chord_accuracy_by_time": ratio(
            int(np.count_nonzero((ref != "") & (ref == pred))), int(np.count_nonzero(ref != ""))
        ),
        "technique_precision": ratio(
            true_effects, sum(b.technique is not None for b in prediction.notes)
        ),
        "technique_recall": ratio(true_effects, sum(a.technique is not None for a in truth.notes)),
    }


def demo_truth():
    reference = Score(duration=40, bpm=96)
    fingering = [
        [(5, 3), (3, 0), (2, 1), (1, 0)],
        [(6, 3), (3, 0), (2, 0), (1, 3)],
        [(6, 1), (3, 2), (2, 1), (1, 1)],
        [(5, 0), (3, 2), (2, 1), (1, 0)],
    ]
    for bar in range(16):
        reference.chords.append(Chord(beat=bar * 4, name=["C", "G", "F", "Am"][bar % 4]))
        for i, slot in enumerate([0, 1, 2, 1, 3, 1, 2, 1]):
            string, fret = fingering[bar % 4][slot]
            beat = bar * 4 + i * 0.5
            t = beat * 60 / 96
            reference.notes.append(
                Note(
                    id=f"b{bar}_{i}",
                    beat=beat,
                    length=0.5,
                    start=t,
                    end=t + 0.3125,
                    pitch=reference.tuning[string - 1] + fret,
                    string=string,
                    fret=fret,
                )
            )
    return reference


def guitarset_truth(path: Path) -> Score:
    """GuitarSet note_midi data_source 0 is low E, opposite to our string numbering."""
    data = json.loads(path.read_bytes())
    truth = Score(duration=data["file_metadata"]["duration"], bpm=60)
    seen = set()
    for track in data["annotations"]:
        if track["namespace"] != "note_midi":
            continue
        string = 6 - int(track["annotation_metadata"]["data_source"])
        if not 1 <= string <= 6 or string in seen:
            raise ValueError(f"Invalid string track in {path.name}")
        seen.add(string)
        for item in track["data"]:
            start, duration = item["time"], item["duration"]
            pitch = round(item["value"])
            fret = pitch - truth.tuning[string - 1]
            # Keep out-of-range pitches in onset metrics without inventing a fingering.
            playable = 0 <= fret <= 24
            truth.notes.append(
                Note(
                    id=f"r{len(truth.notes)}",
                    start=start,
                    end=start + duration,
                    beat=start,
                    length=duration,
                    pitch=pitch,
                    string=string if playable else None,
                    fret=fret if playable else None,
                )
            )
    if len(seen) != 6:
        raise ValueError(f"Missing GuitarSet note tracks in {path.name}")
    return truth


def guitarset(directory: Path, *, player: str | None = None, compare_strings: bool = False):
    from .app.pipeline import fretting, timbre

    if compare_strings:
        timbre.load()  # A missing classifier must not silently produce an identical baseline.
    labels = {p.stem: p for p in directory.rglob("*.jams")}
    results, baseline = {}, {}
    for wav in sorted(directory.rglob("*_mic.wav")):
        name = wav.name.removesuffix("_mic.wav")
        if player is not None and name.split("_")[0] != player:
            continue
        if name not in labels or name in results:
            raise ValueError(f"Missing annotations or duplicate audio for {name}")
        truth = guitarset_truth(labels[name])
        score = analyze(
            wav,
            wav,
            title=name,
            mode="auto",
            tuning=truth.tuning,
            capo=0,
            bpm=None,
            meter=4,
            offset=None,
            progress=lambda *_: None,
        )
        # This loader reads only note_midi. Do not score unannotated techniques.
        results[name] = aggregate([evaluate(truth, score)])
        if compare_strings:
            # Hold detection and quantization fixed, changing only fingering costs.
            fretting.assign(score, timbre_weight=0)
            baseline[name] = aggregate([evaluate(truth, score)])
    if not results:
        raise ValueError("No GuitarSet microphone WAV files found")
    report = {"recordings": results, "total": aggregate(results.values())}
    if compare_strings:
        report["without_strings"] = {"recordings": baseline, "total": aggregate(baseline.values())}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--guitarset", type=Path, help="Directory containing *_mic.wav and *.jams")
    parser.add_argument("--player", help="Only evaluate one GuitarSet player, e.g. 00")
    parser.add_argument("--compare-strings", action="store_true", help="Also run without timbre costs")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prediction", type=Path)
    args = parser.parse_args()
    if (args.player or args.compare_strings) and not args.guitarset:
        parser.error("--player and --compare-strings require --guitarset")
    if args.guitarset:
        if args.reference or args.prediction:
            parser.error("Use --guitarset without score documents.")
        report = guitarset(args.guitarset, player=args.player, compare_strings=args.compare_strings)
        print(json.dumps(report, indent=2))
        raise SystemExit(0)
    if bool(args.reference) != bool(args.prediction):
        parser.error("Provide both score documents, or neither to run the synthesis.")
    start = perf_counter()
    if not args.reference:
        with TemporaryDirectory() as directory:
            wav = Path(directory) / "exercise.wav"
            wav.write_bytes(study())
            truth = demo_truth()
            score = analyze(
                wav,
                wav,
                title="Synth",
                mode="fingerstyle",
                tuning=truth.tuning,
                capo=0,
                bpm=None,
                meter=4,
                offset=None,
                progress=lambda *_: None,
            )
    else:
        truth = Score.model_validate_json(args.reference.read_bytes())
        score = Score.model_validate_json(args.prediction.read_bytes())
    print(
        json.dumps(
            {
                "bpm": score.bpm,
                "wall_time_s": round(perf_counter() - start, 2),
                **evaluate(truth, score),
            },
            indent=2,
        )
    )
