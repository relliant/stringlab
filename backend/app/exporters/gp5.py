"""Bounded, single-track Guitar Pro 5 export for the shared score contract."""

import itertools
import math
from collections import defaultdict
from io import BytesIO

import guitarpro
from guitarpro import models as gp

from backend.app.domain.score import Score

from ._legato import resolve

# One unit is a sixty-fourth note. Bound both sparse and dense inputs before
# constructing the much larger PyGuitarPro object graph.
_GRID = 16
_MAX_BARS = 2048
_MAX_CELLS = 131072
_MAX_NOTES = 60000


def export(score: Score) -> tuple[bytes, list[str]]:
    """Return GP5 bytes and warnings about approximations or omitted data.

    Raises ValueError if the score would exceed the exporter's resource limit.
    Beat positions and lengths are measured in quarter notes, starting at zero.
    """
    warnings: list[str] = []
    if len(score.notes) > _MAX_NOTES:
        raise ValueError("GP5 导出音符数量超过上限")

    def tick(value: float) -> int:
        return math.floor(value * _GRID + 0.5)

    # Include the audio duration so empty and trailing measures are retained.
    extent = max(math.ceil(score.duration * score.bpm / 60 * _GRID), _GRID)
    for note in score.notes:
        if note.string is not None:
            extent = max(extent, tick(note.beat) + 1, tick(note.beat + note.length))
    for chord in score.chords:
        extent = max(extent, tick(chord.beat) + 1)
    bar_ticks = score.meter * _GRID
    bars = max(1, (extent + bar_ticks - 1) // bar_ticks)
    if bars > _MAX_BARS or bars * bar_ticks > _MAX_CELLS:
        raise ValueError("GP5 导出曲长或节奏网格超过上限")

    title = score.title.encode("cp1252", errors="replace").decode("cp1252")
    if title != score.title:
        warnings.append("标题含 GP5 默认编码不支持的字符，已替换。")
    if score.bpm != round(score.bpm):
        warnings.append("GP5 速度取整为整数 BPM。")
    if score.beats:
        warnings.append("GP5 使用固定 BPM；原始节拍时间及变速信息未导出。")
    if score.video_offset:
        warnings.append("视频偏移未导出。")

    song = gp.Song(title=title, tempo=round(score.bpm))
    song.measureHeaders = []
    song.tracks = []
    track = gp.Track(
        song=song,
        name="Guitar",
        offset=score.capo,
        strings=[gp.GuitarString(i + 1, pitch) for i, pitch in enumerate(score.tuning)],
    )
    track.measures = []
    song.tracks.append(track)

    # Resolve overlapping notes on the same string deterministically: the next
    # attack cuts the previous note. Simultaneous attacks retain the first.
    by_string = [[] for _ in range(6)]
    missing = quantized = collisions = techniques = 0
    for note in score.notes:
        if note.string is None:
            missing += 1
            continue
        start = tick(note.beat)
        end = max(start + 1, tick(note.beat + note.length))
        if abs(start / _GRID - note.beat) > 1e-8 or abs(end / _GRID - note.beat - note.length) > 1e-8:
            quantized += 1
        by_string[note.string - 1].append([start, end, note])
    if missing:
        warnings.append(f"{missing} 个未分配弦品的音符未导出。")
    if quantized:
        warnings.append(f"{quantized} 个音符的起止时间已量化到六十四分音符。")

    starts = defaultdict(list)
    ends = defaultdict(list)
    for string_notes in by_string:
        string_notes.sort(key=lambda item: (item[0], item[2].id))
        previous = None
        for item in string_notes:
            if previous is not None and item[0] < previous[1]:
                collisions += 1
                if item[0] == previous[0]:
                    continue
                previous[1] = item[0]
            starts[item[0]].append(item)
            ends[item[1]].append(item)
            previous = item
    # Ends can have changed while resolving overlap; rebuild them after trimming.
    ends.clear()
    for items in starts.values():
        for item in items:
            ends[item[1]].append(item)
            if item[2].technique in ("slide", "bend"):
                techniques += 1
    if collisions:
        warnings.append(f"{collisions} 处同弦重叠已截短或省略。")
    if techniques:
        warnings.append(f"{techniques} 个滑音或推弦技巧缺少目标或幅度，未导出。")
    links, invalid_legato = resolve(score.notes)
    retained = {item[2].id: item for items in starts.values() for item in items}
    notes_by_id = {note.id: note for note in score.notes}
    outgoing = {}
    omitted = 0
    for target_id, source in links.items():
        target = notes_by_id[target_id]
        src_item = retained.get(source.id)
        dst_item = retained.get(target_id)
        # A GP hammer flag points to the next same-string note. The last
        # source segment must end exactly where the destination starts.
        if (
            src_item is None
            or dst_item is None
            or source.string != target.string
            or src_item[1] != dst_item[0]
            or src_item[0] >= dst_item[0]
        ):
            omitted += 1
            continue
        outgoing[source.id] = dst_item[0]
    if invalid_legato:
        warnings.append(f"{invalid_legato} 个击弦或勾弦缺少有效连接，按普通音导出，请校对。")
    if omitted:
        warnings.append(f"{omitted} 个击弦或勾弦因量化或同弦冲突无法安全导出，按普通音导出，请校对。")
    if any(note.technique == "dead" for note in score.notes):
        warnings.append("GP5 闷音仅在起始拍击一次；拆分节拍后的剩余时值不延音。")

    chords = defaultdict(list)
    chord_quantized = False
    chord_encoding = False
    for chord in score.chords:
        at = tick(chord.beat)
        chord_quantized |= abs(at / _GRID - chord.beat) > 1e-8
        name = chord.name.encode("cp1252", errors="replace").decode("cp1252")
        chord_encoding |= name != chord.name
        chords[at].append(name)
    if score.chords:
        warnings.append("和弦仅作为文字标注导出，不包含和弦图或演奏信息。")
    if chord_quantized:
        warnings.append("和弦标注时间已量化到六十四分音符。")
    if chord_encoding:
        warnings.append("和弦名称含 GP5 默认编码不支持的字符，已替换。")
    chord_text = {at: " / ".join(names) for at, names in chords.items()}
    if any(len(text.encode("cp1252")) > 255 for text in chord_text.values()):
        warnings.append("同一位置的和弦文字超过 GP5 长度限制，已截断。")

    # Pre-bucket event positions rather than scanning every event for every bar.
    bar_points = defaultdict(set)
    for at in starts.keys() | ends.keys() | chords.keys():
        if at < bars * bar_ticks:
            bar_points[at // bar_ticks].add(at)

    # Represent each interval as a sequence of standard or dotted durations.
    durations = sorted(
        (
            (units, value, dotted)
            for value in (1, 2, 4, 8, 16, 32, 64)
            for units, dotted in ((64 // value, False), (96 // value, True))
            if units >= 1 and (not dotted or (64 // value) % 2 == 0)
        ),
        reverse=True,
    )
    active = {}
    for bar in range(bars):
        bar_start = bar * bar_ticks
        bar_end = bar_start + bar_ticks
        header = gp.MeasureHeader(
            number=bar + 1,
            start=960 + bar_start * 60,
            timeSignature=gp.TimeSignature(numerator=score.meter),
        )
        song.measureHeaders.append(header)
        measure = gp.Measure(track=track, header=header)
        track.measures.append(measure)
        voice = measure.voices[0]
        points = sorted({bar_start, bar_end} | bar_points[bar])
        for left, right in itertools.pairwise(points):
            for item in ends.get(left, ()):
                active.pop(item[2].string, None)
            for item in starts.get(left, ()):
                active[item[2].string] = item
            pos = left
            while pos < right:
                units, value, dotted = next(d for d in durations if d[0] <= right - pos)
                sounding = {
                    string: item
                    for string, item in active.items()
                    if item[2].technique != "dead" or pos == item[0]
                }
                beat = gp.Beat(
                    voice=voice,
                    start=960 + pos * 60,
                    duration=gp.Duration(value=value, isDotted=dotted),
                    status=gp.BeatStatus.normal if sounding else gp.BeatStatus.rest,
                )
                if pos in chord_text:
                    beat.text = chord_text[pos]
                for string, (start, _, note) in sorted(sounding.items()):
                    effect = gp.NoteEffect(
                        vibrato=note.technique == "vibrato" and pos == start,
                        palmMute=note.technique == "palm_mute",
                        hammer=outgoing.get(note.id) == pos + units,
                    )
                    beat.notes.append(
                        gp.Note(
                            beat=beat,
                            value=note.fret,
                            string=string,
                            velocity=max(15, note.velocity),
                            effect=effect,
                            type=(
                                gp.NoteType.dead
                                if note.technique == "dead"
                                else gp.NoteType.normal
                                if pos == start
                                else gp.NoteType.tie
                            ),
                        )
                    )
                voice.beats.append(beat)
                pos += units

    if any(n.velocity < 15 or (n.velocity - 15) % 16 != 0 for n in score.notes if n.string is not None):
        warnings.append("GP5 力度按格式离散等级近似。")
    output = BytesIO()
    guitarpro.write(song, output, version=(5, 1, 0))
    return output.getvalue(), warnings
