"""Local Basic Pitch ONNX transcription and conservative musical estimates."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from ..domain.score import Chord, Note, Score
from . import attacks, overdrive, polyphonic
from .fretting import assign

_SR = 22050
_CHUNK = 15.0
_CONTEXT = 1.0


def _note_creation():
    from basic_pitch import note_creation

    return note_creation


def _read_segment(handle, start: float, end: float, target_sr: int) -> np.ndarray:
    sr = handle.samplerate
    handle.seek(min(handle.frames, max(0, round(start * sr))))
    samples = handle.read(max(0, round(end * sr) - handle.tell()), dtype="float32", always_2d=True)
    y = samples.mean(axis=1)
    if not np.isfinite(y).all():
        raise ValueError("音频包含非有限数值")
    if sr != target_sr and len(y):
        divisor = math.gcd(sr, target_sr)
        y = signal.resample_poly(y, target_sr // divisor, sr // divisor).astype(np.float32)
    return y


def _rhythm(path: Path, duration: float, bpm: float | None, progress: Callable[[int, str], None]):
    """Compute bounded-memory spectral onset and pitch-class summaries."""
    hop, window = 512, 2048
    sr = 11025
    flux_parts, chroma_parts = [], []
    previous = None
    rms_sum, count = 0.0, 0
    with sf.SoundFile(path) as handle:
        step = 430 * hop / sr
        for start in np.arange(0, duration, step):
            y = _read_segment(handle, float(start), min(duration, float(start) + step), sr)
            rms_sum += float(np.dot(y, y))
            count += len(y)
            if not len(y):
                continue
            n_frames = math.ceil(len(y) / hop)
            if len(y) < window:
                y = np.pad(y, (0, window - len(y)))
            _, _, stft = signal.stft(
                y, fs=sr, nperseg=window, noverlap=window - hop, boundary="zeros", padded=False
            )
            magnitude = np.abs(stft[:, :n_frames])
            delta = np.diff(
                magnitude, axis=1, prepend=magnitude[:, :1] if previous is None else previous[:, None]
            )
            previous = magnitude[:, -1]
            flux_parts.append(np.maximum(delta, 0).sum(axis=0))
            frequencies = np.fft.rfftfreq(window, 1 / sr)
            valid = (frequencies >= 65) & (frequencies <= 1600)
            bins = np.rint(69 + 12 * np.log2(frequencies[valid] / 440)).astype(int) % 12
            chroma = np.zeros((12, magnitude.shape[1]), dtype=np.float32)
            for pitch_class in range(12):
                chroma[pitch_class] = magnitude[valid][bins == pitch_class].sum(axis=0)
            chroma_parts.append(chroma)
            progress(
                min(39, 35 + int(4 * min(duration, float(start) + step) / duration)), "分析节拍和和弦"
            )
    envelope = np.concatenate(flux_parts) if flux_parts else np.zeros(1)
    chroma = np.concatenate(chroma_parts, axis=1) if chroma_parts else np.zeros((12, 1))
    dt = hop / sr
    if bpm is None:
        centered = envelope - envelope.mean()
        lo, hi = int(60 / (200 * dt)), min(len(centered) - 1, int(60 / (60 * dt)))
        if hi > lo and np.max(np.abs(centered)) > 1e-8:
            correlation = signal.fftconvolve(centered, centered[::-1], mode="full")[len(centered) - 1 :]
            lags = np.arange(lo, hi + 1)
            weights = np.exp(-0.5 * (np.log2((60 / (lags * dt)) / 110) / 0.8) ** 2)
            lag = lags[np.argmax(correlation[lo : hi + 1] * weights)]
            # Refine the estimate over longer spans. One STFT hop of rounding
            # error per beat otherwise drifts by several beats over a song.
            periods = [float(lag)]
            for k in range(2, min(65, len(centered) // (2 * lag))):
                center = round(float(np.median(periods[-6:])) * k)
                radius = min(lag // 3, 1 + k // 4)
                start, stop = max(1, center - radius), center + radius + 1
                if stop >= len(correlation):
                    break
                peak = start + int(correlation[start:stop].argmax())
                if correlation[peak] > correlation[0] * 0.12:
                    periods.append(peak / k)
            bpm = float(60 / (np.median(periods[-8:]) * dt))
        else:
            bpm = 96.0
    interval = 60.0 / bpm
    # Phase is estimated from all spectral attacks; beat one is the earliest
    # matching boundary in the audio, not a claim about the musical downbeat.
    times = np.arange(len(envelope)) * dt
    phase_vector = np.sum(envelope * np.exp(2j * np.pi * times / interval))
    phase = (
        float((np.angle(phase_vector) % (2 * np.pi)) * interval / (2 * np.pi))
        if abs(phase_vector) > 1e-10
        else 0.0
    )
    if interval - phase <= dt or phase <= dt:
        phase = 0.0
    beats = np.arange(phase, duration, interval).tolist()[:40000]
    return float(bpm), beats, chroma, dt, math.sqrt(rms_sum / max(count, 1))


def _chords(chroma: np.ndarray, dt: float, beats: list[float], meter: int) -> list[Chord]:
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    templates = []
    for root in range(12):
        for minor in (False, True):
            v = np.full(12, -0.35)
            v[[root, (root + (3 if minor else 4)) % 12, (root + 7) % 12]] = 1
            templates.append((names[root] + ("m" if minor else ""), v))
    result = []
    for index in range(0, len(beats), meter):
        start = int(beats[index] / dt)
        end = int((beats[index + meter] if index + meter < len(beats) else chroma.shape[1] * dt) / dt)
        segment = (
            chroma[:, start : max(start + 1, end)].mean(axis=1)
            if start < chroma.shape[1]
            else np.zeros(12)
        )
        norm = np.linalg.norm(segment)
        if not np.isfinite(norm) or norm < 1e-7:
            continue
        values = sorted(
            ((float(np.dot(segment, t) / (norm * np.linalg.norm(t))), name) for name, t in templates),
            reverse=True,
        )
        confidence = float(np.clip((values[0][0] - values[1][0]) * 3, 0, 1))
        if values[0][0] > 0.2:
            result.append(Chord(beat=float(index), name=values[0][1], confidence=confidence))
    return result


def _technique(bends) -> str | None:
    if bends is None or len(bends) < 8:
        return None
    b = np.asarray(bends, dtype=float)
    if not np.isfinite(b).all():
        return None
    # Basic Pitch contour bends are in thirds of a semitone.
    smooth = np.convolve(b, np.ones(5) / 5, mode="valid")
    delta = float(np.median(smooth[-3:]) - np.median(smooth[:3]))
    if delta >= 2 and np.mean(np.diff(smooth) >= -0.1) > 0.65:
        return "bend"
    centered = smooth - np.mean(smooth)
    crossings = np.count_nonzero(np.diff(np.sign(centered)))
    if np.ptp(smooth) >= 1.5 and crossings >= 4:
        return "vibrato"
    return None


def _legato(score: Score, guitar: Path) -> None:
    # Quiet attacks between adjacent notes on the same assigned string can
    # suggest hammer-ons or pull-offs; these are hypotheses, not evidence of
    # the player's actual technique.
    previous = {}
    with sf.SoundFile(guitar) as handle:
        for note in sorted(score.notes, key=lambda n: n.start):
            if note.string is None:
                continue
            old = previous.get(note.string)
            previous[note.string] = note
            if (
                old is None
                or note.technique is not None
                or not 1 <= abs(note.pitch - old.pitch) <= 3
                or not -0.02 <= note.start - old.end <= 0.09
                or note.start < 0.05
            ):
                continue
            y = _read_segment(handle, note.start - 0.04, note.start + 0.04, 11025)
            mid = len(y) // 2
            if mid == 0 or len(y) - mid == 0:
                continue
            before = float(np.sqrt(np.mean(y[:mid] ** 2)))
            after = float(np.sqrt(np.mean(y[mid:] ** 2)))
            if before > 0.002 and after < before * 1.25:
                note.technique = "hammer" if note.pitch > old.pitch else "pull"


def _infer(
    y: np.ndarray, session, note_creation, validator=None, dense=None, playable=None, specialist=None
):
    output = _activations(y, session)
    return _decode(y, output, note_creation, validator, dense, playable, specialist) if output else []


def _activations(y: np.ndarray, session):
    from basic_pitch.constants import ANNOTATIONS_FPS, AUDIO_N_SAMPLES, FFT_HOP

    overlap = 30 * FFT_HOP
    hop = AUDIO_N_SAMPLES - overlap
    padded = np.pad(y, (overlap // 2, 0))
    output = {"note": [], "onset": [], "contour": []}
    for start in range(0, len(padded), hop):
        window = padded[start : start + AUDIO_N_SAMPLES]
        window = np.pad(window, (0, AUDIO_N_SAMPLES - len(window))).astype(np.float32)
        values = session.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
            {"serving_default_input_2:0": window[None, :, None]},
        )
        for key, value in zip(output, values):
            array = np.asarray(value)
            if (
                array.ndim != 3
                or array.shape[0] != 1
                or array.shape[1] <= 30
                or not np.isfinite(array).all()
            ):
                raise ValueError("Basic Pitch 返回无效推理结果")
            output[key].append(array[0, 15:-15])
    frames = int(np.floor(len(y) * ANNOTATIONS_FPS / _SR))
    if frames < 2:
        return []
    for key in output:
        matrix = np.concatenate(output[key], axis=0)[:frames]
        expected = 264 if key == "contour" else 88
        if matrix.shape[1] != expected:
            raise ValueError("Basic Pitch 返回无效维度")
        # Let the postprocessor close notes at the end of short clips.
        output[key] = np.pad(matrix, ((0, 20), (0, 0)))
    if max(float(np.max(output["note"])), float(np.max(output["onset"]))) < 1e-6:
        return []
    return output


# 60 ms Hann windows every 15 ms. Project onto the candidate pitch so a
# simultaneous pluck on another string doesn't count as a new attack here.
_STEP = round(_SR * 0.015)


@lru_cache(maxsize=88)
def _partials(pitch: int) -> np.ndarray:
    frequency = 440 * 2 ** ((pitch - 69) / 12)
    phase = -2j * np.pi * frequency * np.arange(4 * _STEP) / _SR
    return np.hanning(len(phase)) * np.exp(np.arange(1, 4)[:, None] * phase)


def _attack(y: np.ndarray, start: float, pitch: int) -> tuple[float, float, bool] | None:
    """Measure rises in partials and phase discontinuity near a potential pluck."""
    center = round(start * _SR)
    if center < 7 * _STEP or center + 6 * _STEP > len(y):
        return None
    segment = y[center - 7 * _STEP : center + 6 * _STEP]
    frames = np.lib.stride_tricks.sliding_window_view(segment, 4 * _STEP)[::_STEP]
    projection = np.einsum("ij,kj->ik", frames, _partials(pitch))
    bands = np.abs(projection)
    if bands.max() < 1e-6:
        return None

    def rise(levels):
        # Include the centre window to catch a brief mute before re-picking.
        return float(levels[6:].max() / max(levels[:6].min(), 1e-7))

    # On compressed strums a new pluck can reset phase without getting louder.
    # Predict the phase at the attack from -60/-30 ms and +30/+60 ms. Their
    # difference cancels the steady rotation of a slightly detuned string.
    z = projection[:, 0]
    before = z[3] ** 2 * z[1].conjugate()
    after = z[7] ** 2 * z[9].conjugate()
    reset = abs(np.angle(after * before.conjugate())) > np.pi / 3
    return rise(bands[:, 0]), rise(bands.sum(axis=1)), bool(reset)


def _decode(y, output, note_creation, validator=None, dense=None, playable=None, specialist=None):
    # Keep the actual onset activation separate from mean frame confidence.
    # Basic Pitch also proposes notes from residual frames without an onset.
    frames, onsets = output["note"], output["onset"]
    notes = note_creation.output_to_notes_polyphonic(
        frames,
        onsets,
        onset_thresh=0.55,
        frame_thresh=0.36,
        min_note_len=5,
        infer_onsets=True,
        min_freq=None,
        max_freq=None,
    )
    times = note_creation.model_frames_to_time(len(frames))
    candidates = []
    for s, e, pitch, level, bends in note_creation.get_pitch_bends(output["contour"], notes):
        column = pitch - note_creation.MIDI_OFFSET
        onset = float(onsets[s, column])
        peak = float(frames[s:e, column].max())
        candidates.append(
            (float(times[s]), float(times[e]), int(pitch), float(level), bends, onset, peak)
        )
    # Filter with the full chunk context before clipping to the 15 s core.
    notes = _refine_attacks(
        y, sorted(candidates, key=lambda x: (x[0], x[2])), review_sustains=validator is not None
    )
    offset = note_creation.MIDI_OFFSET
    if validator is not None:
        notes = attacks.refine(y, output, times, offset, notes, validator)
    if dense is not None:
        if specialist is not None:
            driven = specialist.review(y, output, times, offset, notes, playable)
            if driven:
                return driven
        maps = polyphonic.predict(y, output, times, offset, dense)
        notes = polyphonic.fuse(y, times, maps, notes, playable=playable)
    return notes


def _octave_artifact(y, start, pitch, duration, neighbors):
    """Require spectral support before dropping either note of a possible octave."""
    pos = round(start * _SR)
    window = y[pos : pos + 4 * _STEP]
    if len(window) < 4 * _STEP:
        return False
    fundamental, second, third = np.abs(_partials(pitch) @ window)
    for time, _, other, *_ in neighbors:
        # A short residual with no fundamental just before a real attack.
        if (
            other == pitch
            and duration < 0.1
            and abs(time - start - duration) < 0.025
            and fundamental < 0.15 * second
            and third < 0.2 * second
        ):
            return True
        if abs(time - start) < 0.04:
            if other == pitch + 12 and fundamental < 0.6 * second and third < 0.4 * second:
                return True
            if other == pitch - 12 and second + third < 0.35 * fundamental:
                return True
    return False


def _refine_attacks(y, candidates, *, review_sustains=False):
    kept, last = [], {}
    left = right = 0
    for start, end, pitch, level, bends, onset, peak in candidates:
        prev = last.get(pitch)
        adjacent = prev is not None and -0.015 <= start - kept[prev][1] <= 0.035
        if adjacent or onset < 0.6:
            evidence = _attack(y, start, pitch)
            if evidence is not None:
                fundamental, combined, reset = evidence
                if adjacent:
                    a, b, _, strength, curve = kept[prev]
                    if (
                        not reset
                        and onset < 0.86
                        and (level < strength * 1.03 or onset < 0.75)
                        and (fundamental < 1.5 or combined < 1.5)
                        and (
                            end - a < 2.5
                            or (
                                review_sustains
                                and min(start - a, end - start) >= 0.4
                                and onset < 0.75
                                and fundamental < 1.65
                                and combined < 1.25
                                and attacks.steady_sustain(y, start)
                            )
                        )
                    ):
                        kept[prev] = (a, max(b, end), pitch, strength, curve)
                        continue
                elif onset < 0.58 and level < 0.58 and combined < 1.7:
                    continue
        if peak < 0.49 and level < 0.42 and onset < 0.8:
            continue
        if level < 0.51 and onset < 0.85 and not adjacent:
            while candidates[left][0] < start - 0.04:
                left += 1
            while right < len(candidates) and candidates[right][0] <= start + 0.125:
                right += 1
            stronger = [n for n in candidates[left:right] if n[3] > level + 0.08]
            if stronger and _octave_artifact(y, start, pitch, end - start, stronger):
                continue
        last[pitch] = len(kept)
        kept.append((start, end, pitch, level, bends))
    return kept


def _slide_candidates(score: Score, events):
    # An abrupt pitch step on the same string alone is not evidence for a slide.
    last = {}
    for note, event in zip(score.notes, events):
        if not note.string:
            continue
        if note.string in last:
            previous, bends = last[note.string]
            diff = note.pitch - previous.pitch
            if (
                bends is not None
                and len(bends) >= 6
                and previous.fret
                and note.fret
                and 1 <= abs(diff) <= 7
                and abs(note.start - previous.end) < 0.08
            ):
                change = np.median(bends[-3:]) - np.median(bends[-6:-3])
                if change * np.sign(diff) >= 1.5:
                    previous.technique = "slide"
        last[note.string] = (note, event[4])


def rapid_notes(events, *, minimum=4, max_overlap=0.025):
    """Find short pluck runs for evidence review (three) or quantization (four)."""
    rapid = set()
    first = 0
    for i, (s, e, *_) in enumerate(events):
        if i and (not 0.06 <= s - events[i - 1][0] <= 0.16 or events[i - 1][1] > s + max_overlap):
            first = i
        if i - first + 1 >= minimum:
            rapid.update(range(i + 1 - minimum, i + 1))
    return rapid


def analyze(
    audio: Path,
    guitar: Path,
    *,
    title: str,
    mode: str,
    tuning: list[int],
    capo: int,
    bpm: float | None,
    meter: int,
    offset: float | None,
    progress: Callable[[int, str], None],
    string_model: bool = True,
    attack_model: bool = True,
    polyphonic_model: bool = True,
    drive_model: bool = True,
    guitar_bus: Path | None = None,
) -> Score:
    if mode not in {"auto", "mix", "fingerstyle", "chords", "solo"}:
        raise ValueError("未知转录模式")
    # Validate caller parameters before doing inference.
    with sf.SoundFile(audio) as source, sf.SoundFile(guitar) as track:
        duration = source.frames / source.samplerate
        guitar_duration = track.frames / track.samplerate
        track_format = track.samplerate, track.channels, track.frames
    score = Score(
        title=title,
        duration=duration,
        bpm=96 if bpm is None else bpm,
        meter=meter,
        tuning=tuning,
        capo=capo,
    )
    progress(35, "分析节拍和和弦")
    tempo, beats, chroma, dt, original_rms = _rhythm(Path(audio), duration, bpm, progress)
    if offset is not None:
        if not 0 <= offset < duration:
            raise ValueError("第一拍应在素材范围内")
        beats = np.arange(offset, duration, 60 / tempo).tolist()
    score.bpm, score.beats = tempo, beats
    score.chords = _chords(chroma, dt, beats, meter)
    progress(40, "加载 Basic Pitch ONNX 模型")
    import onnxruntime as ort
    from basic_pitch import ICASSP_2022_MODEL_PATH

    note_creation = _note_creation()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(ICASSP_2022_MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
    )
    validator = attacks.load() if attack_model else None
    dense = polyphonic.load() if polyphonic_model else None
    drive = overdrive.load() if dense is not None and drive_model else None
    specialist = (
        overdrive.Specialist(drive, separated=guitar_bus is not None) if drive is not None else None
    )
    bus_specialist = (
        overdrive.Specialist(drive) if drive is not None and guitar_bus is not None else None
    )
    playable = {pitch + fret for pitch in tuning for fret in range(capo, 25)}
    if polyphonic_model and dense is None:
        score.warnings.append("多音模型未加载，使用原有转录流程。")
    raw = []
    driven_chunks = set()
    review = guitar_bus is not None and attack_model
    if review:
        from .lead_recovery import recover

        info = sf.info(guitar_bus)
        if track_format[:2] != (2 * _SR, 2) or track_format != (
            info.samplerate,
            info.channels,
            info.frames,
        ):
            review = False
            score.warnings.append("合并吉他与主奏未对齐，跳过漏音复核。")
    recovered = False
    energy, samples = 0.0, 0
    analyzed_duration = min(duration, guitar_duration)
    with sf.SoundFile(guitar) as handle:
        for index, core_start in enumerate(np.arange(0, analyzed_duration, _CHUNK)):
            core_start = float(core_start)
            core_end = min(analyzed_duration, core_start + _CHUNK)
            start = max(0.0, core_start - _CONTEXT)
            end = min(analyzed_duration, core_end + _CONTEXT)
            y = _read_segment(handle, start, end, _SR)
            a, b = int((core_start - start) * _SR), int((core_end - start) * _SR)
            energy += float(np.dot(y[a:b], y[a:b]))
            samples += len(y[a:b])
            if len(y) and np.max(np.abs(y)) >= 1e-5:
                try:
                    events = _infer(y, session, note_creation, validator, dense, playable, specialist)
                    if dense is not None and specialist is not None and specialist.used:
                        driven_chunks.add(index)
                except polyphonic.PredictionError:
                    dense = None
                    score.warnings.append("多音模型运行异常，从本段起使用原有转录流程。")
                    events = _infer(y, session, note_creation, validator)
                if review and events:
                    progress(41 + int(33 * core_start / analyzed_duration), "对照合并吉他复核主奏起音")
                    stereo, _ = sf.read(
                        guitar_bus,
                        start=round(start * 2 * _SR),
                        stop=round(end * 2 * _SR),
                        dtype="float32",
                    )
                    bus = signal.resample_poly(stereo.mean(1), 1, 2)
                    side = signal.resample_poly((stereo[:, 0] - stereo[:, 1]) * 0.5, 1, 2)
                    try:
                        combined = _infer(
                            bus, session, note_creation, validator, dense, playable, bus_specialist
                        )
                    except polyphonic.PredictionError:
                        review = False
                        score.warnings.append("合并吉他复核失败，已保留主奏检出。")
                    else:
                        events, added = recover(
                            events,
                            combined,
                            bus,
                            side,
                            y,
                            playable,
                            (beats[0] if beats else 0.0) - start,
                            tempo,
                        )
                        recovered |= added > 0
                for event in events:
                    if len(event) != 5:
                        continue
                    s, e, pitch, amp, bends = event
                    if not all(np.isfinite(v) for v in (s, e, pitch, amp)):
                        continue
                    s, e = float(s) + start, min(float(e) + start, analyzed_duration)
                    if not 0 <= s < e or e <= core_start or s >= core_end or not 0 <= int(pitch) <= 127:
                        continue
                    continuation = s < core_start
                    s, e = max(s, core_start), min(e, core_end)
                    if continuation:
                        previous = next(
                            (
                                j
                                for j in range(len(raw) - 1, -1, -1)
                                if raw[j][2] == int(pitch) and abs(raw[j][1] - core_start) < 0.04
                            ),
                            None,
                        )
                        if previous is not None:
                            old = raw[previous]
                            raw[previous] = (old[0], e, old[2], max(old[3], float(amp)), old[4])
                            continue
                    raw.append((s, e, int(pitch), float(amp), bends))
            progress(min(74, 41 + int(33 * core_end / max(analyzed_duration, 1e-9))), "转录吉他音轨")
    if recovered:
        score.warnings.append("已参考合并吉他补入主奏起音，请核对重拨和八度音。")
    if any(model is not None and model.failed for model in (specialist, bus_specialist)):
        score.warnings.append("失真模型运行异常，已回退到通用多音转录。")
    raw.sort(key=lambda x: (x[0], x[2]))
    if len(raw) > 60000:
        raw = raw[:60000]
        score.warnings.append("音符数量超过上限，已截断，请分段转录。")
    first = beats[0] if beats else 0.0
    # A pickup before the estimated beat must not collapse multiple fast
    # attacks onto beat zero. An explicitly chosen first beat always wins.
    rapid = rapid_notes(raw) if attack_model else set()
    if offset is None and 0 in rapid and raw[0][0] < first - 60 / tempo / 8:
        first = raw[0][0]
        score.beats = np.arange(first, duration, 60 / tempo).tolist()[:40000]
        score.chords = _chords(chroma, dt, score.beats, meter)
    last_pitch: dict[int, Note] = {}
    for i, (start, end, pitch, amp, bends) in enumerate(raw):
        grid = 8 if i in rapid else 4
        beat = max(0.0, round((start - first) * tempo / 60 * grid) / grid)
        length = max(1 / grid, round((end - start) * tempo / 60 * grid) / grid)
        if i in rapid and i - 1 in rapid:
            preceding = score.notes[-1]
            if preceding.beat < beat and preceding.end <= start + 0.025:
                preceding.length = min(preceding.length, beat - preceding.beat)
        # Independent rounding can put the tail of a note over its next pluck.
        # Only shorten the notation, leaving both media timestamps intact.
        prev = last_pitch.get(pitch)
        if prev is not None and beat > prev.beat and prev.end <= start + 0.02:
            prev.length = min(prev.length, beat - prev.beat)
        score.notes.append(
            Note(
                id=f"n{i + 1}",
                pitch=pitch,
                start=start,
                end=end,
                beat=beat,
                length=length,
                velocity=int(np.clip(round(amp * 127), 1, 127)),
                confidence=float(np.clip(amp, 0, 1)),
                technique=_technique(bends),
            )
        )
        last_pitch[pitch] = score.notes[-1]
    guitar_rms = math.sqrt(energy / max(samples, 1))
    if (
        guitar_rms < 0.003
        or (original_rms > 0.01 and guitar_rms < original_rms * 0.03)
        or not score.notes
    ):
        score.warnings.append("吉他信号较弱或未检测到吉他音符，请检查分轨并人工校对。")
    if abs(duration - guitar_duration) > 0.1:
        score.warnings.append("原曲和吉他分轨时长不同，转录仅覆盖两者共有部分。")
    if string_model:
        from .timbre import score_strings

        progress(75, "根据泛音和衰减辨别琴弦")
        score_strings(score, guitar)
    progress(76, "计算可弹指法")
    if driven_chunks:
        driven_notes = [n for n in score.notes if int(n.start // _CHUNK) in driven_chunks]
        preferences = overdrive.prepare_strums(driven_notes, tuning, capo)
        assign(score, preferences=preferences)
    else:
        assign(score)
    progress(77, "估算演奏技巧")
    _legato(score, Path(guitar))
    if mode in ("auto", "solo", "fingerstyle"):
        _slide_candidates(score, raw)
    if any(n.technique for n in score.notes):
        score.warnings.append("演奏技巧由起音和音高变化估计，需要人工确认。")
    progress(78, "转录完成")
    return Score.model_validate_json(score.model_dump_json())
