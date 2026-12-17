"""Compare complete Qwen plans with local fingering on GuitarSet recordings.

Run with python -m backend.benchmark_qwen --guitarset DIR --player 00 --limit 10.
Only matched, labeled notes in successful Qwen windows enter the accuracy comparison.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from .app.pipeline.transcribe import analyze
from .app.services import phrase, qwen
from .benchmark import guitarset_truth, match_notes, ratio


def matched_notes(truth, score, tolerance=0.05):
    """Match once per recording using the same pitch/onset rule as benchmark.evaluate."""
    pairs, _, _ = match_notes(truth, score, tolerance)
    return {n.id: (r.string, r.fret) for r, n in pairs if r.string is not None}


def windows(score, matched):
    """Yield non-overlapping phrase windows containing at least one matched note."""
    ordered = sorted(score.notes, key=lambda n: (n.beat, n.pitch))
    next_beat = float("-inf")
    for note in ordered:
        if note.beat < next_beat:
            continue
        try:
            _, right, notes, _, _ = phrase._window(score, note.id)
        except ValueError:
            # An oversized bar cannot be evaluated by phrase.advise.
            next_beat = (int(note.beat // score.meter) + 1) * score.meter
            continue
        next_beat = right
        if any(n.id in matched for n in notes):
            yield note, notes


def correctness(option, current, matched):
    positions = current.copy()
    for change in option["changes"]:
        if change["note_id"] in positions:
            positions[change["note_id"]] = (change["string"], change["fret"])
    return {key: value == matched[key] for key, value in positions.items()}


def benchmark(
    directory, *, player="00", limit=10, names=None, per_recording=None, baseline_audio=False
):
    if per_recording is not None and per_recording < 1:
        raise ValueError("per_recording must be positive")
    if limit < 1:
        raise ValueError("limit must be positive")
    labels = {p.stem: p for p in directory.rglob("*.jams")}
    audio = []
    seen = set()
    for wav in sorted(directory.rglob("*_mic.wav")):
        name = wav.name.removesuffix("_mic.wav")
        if names and name not in names:
            continue
        if player is not None and name.split("_")[0] != player:
            continue
        if name not in labels or name in seen:
            raise ValueError(f"Missing annotations or duplicate audio for {name}")
        seen.add(name)
        audio.append((name, wav, labels[name]))
    if names:
        if set(names) != seen or len(names) != len(seen):
            raise ValueError("Requested GuitarSet recordings missing or duplicated")
        audio.sort(key=lambda row: names.index(row[0]))
    if not audio:
        raise ValueError("No GuitarSet microphone WAV files found")

    statuses = Counter()
    totals = Counter()
    latencies = []
    successful_latencies = []
    processed = 0
    stopped = False
    for name, wav, label in audio:
        truth = guitarset_truth(label)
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
            polyphonic_model=not baseline_audio,
        )
        matched = matched_notes(truth, score)
        for i, (anchor, notes) in enumerate(windows(score, matched)):
            if per_recording and i >= per_recording:
                break
            start = perf_counter()
            result = phrase.advise(score, qwen.Request(note_id=anchor.id, goal="original"))
            elapsed = perf_counter() - start
            processed += 1
            status = "success" if result["source"] == "qwen" else result.get("status", "unavailable")
            statuses[status] += 1
            if status not in ("single_plan", "not_configured"):
                latencies.append(elapsed)
            if status == "success":
                successful_latencies.append(elapsed)
                relevant = [n for n in notes if n.id in matched]
                current = {n.id: (n.string, n.fret) for n in relevant}

                baseline = {key: value == matched[key] for key, value in current.items()}
                selected = next(opt for opt in result["options"] if opt["id"] == result["selected"])
                local = correctness(result["options"][0], current, matched)
                chosen = correctness(selected, current, matched)
                totals["notes"] += len(relevant)
                totals["transcription_correct"] += sum(baseline.values())
                totals["local_correct"] += sum(local.values())
                totals["qwen_correct"] += sum(chosen.values())
                totals["candidate_ceiling_correct"] += max(
                    sum(correctness(opt, current, matched).values()) for opt in result["options"]
                )
                totals["improved"] += sum(not local[k] and chosen[k] for k in local)
                totals["worsened"] += sum(local[k] and not chosen[k] for k in local)
            if status == "auth_failed":
                stopped = True
                break
            if processed >= limit:
                break
        if stopped or processed >= limit:
            break
    count = totals["notes"]
    return {
        "player": player,
        "goal": "original",
        "window_limit": limit,
        "per_recording": per_recording,
        "baseline_audio": baseline_audio,
        "windows": processed,
        "statuses": dict(statuses),
        "stopped_on_auth_failure": stopped,
        "mean_latency_seconds": round(sum(latencies) / len(latencies), 4) if latencies else None,
        "latency_windows": len(latencies),
        "mean_success_seconds": ratio(sum(successful_latencies), len(successful_latencies)),
        "success_rate": ratio(len(successful_latencies), len(latencies)),
        "comparison": {
            "matched_notes": count,
            "transcription_correct": totals["transcription_correct"],
            "transcription_accuracy": ratio(totals["transcription_correct"], count),
            "local_correct": totals["local_correct"],
            "qwen_correct": totals["qwen_correct"],
            "candidate_ceiling_correct": totals["candidate_ceiling_correct"],
            "local_accuracy": ratio(totals["local_correct"], count),
            "qwen_accuracy": ratio(totals["qwen_correct"], count),
            "candidate_ceiling_accuracy": ratio(totals["candidate_ceiling_correct"], count),
            "improved": totals["improved"],
            "worsened": totals["worsened"],
            "improved_rate": ratio(totals["improved"], count),
            "worsened_rate": ratio(totals["worsened"], count),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guitarset", type=Path, required=True)
    parser.add_argument("--player", default="00")
    parser.add_argument("--limit", type=int, default=10, help="Maximum phrase windows")
    parser.add_argument(
        "--only", nargs="+", help="Recording names in the requested order, without _mic.wav"
    )
    parser.add_argument("--per-recording", type=int, help="Maximum windows for each recording")
    parser.add_argument(
        "--baseline-audio",
        action="store_true",
        help="Use round 3 transcription for a paired comparison",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        report = benchmark(
            args.guitarset,
            player=args.player,
            limit=args.limit,
            names=args.only,
            per_recording=args.per_recording,
            baseline_audio=args.baseline_audio,
        )
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
