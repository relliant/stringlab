"""Independent score exporters. Beat positions are quarter notes from beat zero."""

import itertools
from io import BytesIO

import mido

from backend.app.domain.score import Score


def _midi(score: Score) -> tuple[bytes, list[str]]:
    ticks_per_beat = 480
    warnings = ["MIDI 不保留弦品、和弦标注、技巧、候选指法及编辑元数据。"]
    if any(n.string is None for n in score.notes):
        warnings.append("存在未分配弦品的音符；MIDI 已按原音高保留，请校对指法。")
    if score.video_offset:
        warnings.append("MIDI 不保留视频偏移。")
    midi = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat, charset="utf-8")
    if not score.title.isascii():
        warnings.append("MIDI 标题使用 UTF-8；部分播放器可能无法正确显示中文。")
    track = mido.MidiTrack()
    midi.tracks.append(track)
    events = []

    # Sorting priority places note-offs before note-ons at the same instant.
    def add(tick, priority, message):
        events.append((tick, priority, len(events), message))

    add(0, 0, mido.MetaMessage("track_name", name=score.title))
    add(0, 0, mido.MetaMessage("time_signature", numerator=score.meter, denominator=4))
    tempo = round(60_000_000 / score.bpm)
    if len(score.beats) >= 2:
        # The first beat anchors score beat 0; absolute media offset is metadata.
        if score.beats[0] != 0:
            warnings.append("MIDI 从谱面第一拍开始，原始音频起始偏移未保留。")
        previous = None
        for index, (a, b) in enumerate(zip(score.beats, score.beats[1:])):
            current = round((b - a) * 1_000_000)
            if not 1 <= current <= 0xFFFFFF:
                raise ValueError("节拍间隔超出 MIDI 速度范围")
            if current != previous:
                add(index * ticks_per_beat, 0, mido.MetaMessage("set_tempo", tempo=current))
                previous = current
        warnings.append("最后一个已知节拍之后沿用最后一段节拍速度。")
    else:
        add(0, 0, mido.MetaMessage("set_tempo", tempo=tempo))
        if score.beats:
            warnings.append("节拍时间不足以推算变速，使用固定 BPM。")
    quantized = False
    intervals = {}
    dead_count = sum(note.technique == "dead" for note in score.notes)
    if dead_count:
        warnings.append(f"MIDI 已省略 {dead_count} 个不发音的闷音（x），未将占位音高作为音符播放。")
    for note in score.notes:
        if note.technique == "dead":
            continue
        start = round(note.beat * ticks_per_beat)
        end = round((note.beat + note.length) * ticks_per_beat)
        if end <= start:
            end = start + 1
        quantized |= (
            abs(start / ticks_per_beat - note.beat) > 1e-9
            or abs(end / ticks_per_beat - note.beat - note.length) > 1e-9
        )
        add(start, 2, mido.Message("note_on", note=note.pitch, velocity=note.velocity))
        add(end, 1, mido.Message("note_off", note=note.pitch, velocity=0))
        intervals.setdefault(note.pitch, []).append((start, end))
    if quantized:
        warnings.append("MIDI 时间量化至四分音符的 1/480。")
    if any(
        any(b[0] < a[1] for a, b in itertools.pairwise(items))
        for items in (sorted(v) for v in intervals.values())
    ):
        warnings.append("同音高音符重叠；部分 MIDI 播放器可能无法区分各音符的结束时间。")
    events.sort(key=lambda event: event[:3])
    last = 0
    for tick, _, _, message in events:
        delta = tick - last
        if delta > 0x0FFFFFFF:
            raise ValueError("MIDI 时间间隔超出格式限制")
        track.append(message.copy(time=delta))
        last = tick
    result = BytesIO()
    try:
        midi.save(file=result)
    except (ValueError, UnicodeEncodeError, OverflowError) as exc:
        raise ValueError("无法编码 MIDI：" + str(exc)) from exc
    return result.getvalue(), warnings


def render(score: Score, fmt: str) -> tuple[bytes, list[str]]:
    """Export a score and return file bytes and Chinese loss warnings.

    Unknown formats and scores too large for a format raise ValueError.
    """
    if not isinstance(score, Score):
        raise TypeError("乐谱必须是 Score 对象")
    if fmt == "json":
        return score.model_dump_json().encode("utf-8"), []
    if fmt == "mid":
        return _midi(score)
    if fmt == "gp5":
        from .gp5 import export
    elif fmt == "musicxml":
        from .musicxml import export
    elif fmt in ("pdf", "txt"):
        from .printable import pdf, txt

        export = pdf if fmt == "pdf" else txt
    else:
        raise ValueError("不支持的导出格式")
    data, warnings = export(score)
    warnings.append(
        "此格式不保留完整的音符 ID、候选指法、来源、置信度和锁定等编辑信息；请同时保存工程 JSON。"
    )
    return data, warnings
