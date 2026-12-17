"""Standalone, bounded MusicXML 4.0 exporter for the shared score model."""

import re
from bisect import bisect_left, insort
from collections import defaultdict
from heapq import heappop, heappush
from xml.etree import ElementTree as ET

from ._legato import resolve

# 480 divisions per quarter preserve common tuplets and allow integer durations.
_DIVISIONS = 480
_MAX_MEASURES = 10000
_MAX_SEGMENTS = 100000
_MAX_BYTES = 32 * 1024 * 1024
_PITCHES = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
)
_INVALID_XML = re.compile("[^\x09\x0a\x0d\x20-퟿-�\U00010000-\U0010ffff]")


def _text(parent, tag, value, **attrs):
    element = ET.SubElement(parent, tag, attrs)
    element.text = str(value)
    return element


def _pitch(parent, pitch, prefix=""):
    step, alter = _PITCHES[pitch % 12]
    _text(parent, prefix + "step", step)
    if alter:
        _text(parent, prefix + "alter", alter)
    _text(parent, prefix + "octave", pitch // 12 - 1)


def export(score) -> tuple[bytes, list[str]]:
    """Return MusicXML bytes and warnings; reject exports exceeding resource limits.

    Beat positions and lengths are quantized to 1/480 quarter note. Chord names
    are printed as text because the score does not define a chord grammar.
    """
    warnings = []
    quantized = False
    cleaned = False

    def clean(value):
        nonlocal cleaned
        result = _INVALID_XML.sub("�", value)
        cleaned |= result != value
        return result

    def ticks(value):
        nonlocal quantized
        scaled = value * _DIVISIONS
        rounded = round(scaled)
        if abs(scaled - rounded) > 1e-7:
            quantized = True
        return rounded

    bar = score.meter * _DIVISIONS
    events = []
    unassigned = 0
    techniques = set()
    segments = 0
    last_tick = 0
    for note in score.notes:
        if note.pitch < 12:
            raise ValueError("MusicXML 音高超出支持的八度范围（MIDI 音高须至少为 12）")
        start = ticks(note.beat)
        end = ticks(note.beat + note.length)
        if end <= start:
            end = start + 1
            quantized = True
        segments += (end - 1) // bar - start // bar + 1
        if segments > _MAX_SEGMENTS:
            raise ValueError("MusicXML 音符片段过多，超过导出限制")
        last_tick = max(last_tick, end - 1)
        events.append((start, end, note))
        if note.string is None:
            unassigned += 1
        if note.technique:
            techniques.add(note.technique)

    legato, slides = resolve(score.notes, warnings, events)
    slide_stops = {target.id for target in slides.values()}
    notes_by_id = {note.id: note for note in score.notes}
    starts = defaultdict(list)
    stops = defaultdict(list)
    active = []
    numbers = list(range(1, 17))
    omitted_legato = 0
    ordered_links = sorted(
        legato.items(),
        key=lambda item: (ticks(item[1].beat), ticks(notes_by_id[item[0]].beat), item[0]),
    )
    for target_id, source in ordered_links:
        target = notes_by_id[target_id]
        start, stop = ticks(source.beat), ticks(target.beat)
        if stop <= start:
            omitted_legato += 1
            continue
        while active and active[0][0] <= start:
            _, number = heappop(active)
            heappush(numbers, number)
        if not numbers:
            omitted_legato += 1
            continue
        number = heappop(numbers)
        heappush(active, (stop, number))
        link = ("hammer-on" if target.technique == "hammer" else "pull-off", str(number))
        starts[source.id].append(link)
        stops[target_id].append(link)

    chords = []
    for chord in score.chords:
        position = ticks(chord.beat)
        last_tick = max(last_tick, position)
        chords.append((position, chord.name))
    measure_count = last_tick // bar + 1
    if measure_count > _MAX_MEASURES:
        raise ValueError("MusicXML 小节数过多，超过导出限制")

    # Identical intervals form a chord; interval partitioning assigns all other
    # overlapping events to separate voices without losing their durations.
    events.sort(key=lambda event: (event[0], event[1], event[2].id))
    by_measure = defaultdict(lambda: defaultdict(list))
    busy = []
    free = []
    slide_voices = {}
    voice_count = 0
    i = 0
    while i < len(events):
        start, end, _ = events[i]
        j = i + 1
        while j < len(events) and events[j][0] == start and events[j][1] == end:
            j += 1
        while busy and busy[0][0] <= start:
            _, voice = heappop(busy)
            insort(free, voice)
        # Voices are written one at a time. Keep a slide in its source voice
        # or a later one so a reader never encounters the stop before the start.
        first_voice = max(slide_voices.get(events[k][2].id, 1) for k in range(i, j))
        slot = bisect_left(free, first_voice)
        if slot < len(free):
            voice = free.pop(slot)
        else:
            voice_count += 1
            voice = voice_count
        for k in range(i, j):
            target = slides.get(events[k][2].id)
            if target:
                slide_voices[target.id] = voice
        heappush(busy, (end, voice))
        for pos in range(start // bar, (end - 1) // bar + 1):
            part_start = max(start, pos * bar)
            part_end = min(end, (pos + 1) * bar)
            by_measure[pos][voice].append(
                (
                    part_start - pos * bar,
                    part_end - part_start,
                    start < part_start,
                    part_end < end,
                    i,
                    j,
                )
            )
        i = j

    chord_measures = defaultdict(list)
    for position, name in chords:
        chord_measures[position // bar].append((position % bar, name))

    root = ET.Element("score-partwise", version="4.0")
    work = ET.SubElement(root, "work")
    _text(work, "work-title", clean(score.title))
    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    _text(score_part, "part-name", "Guitar")
    part = ET.SubElement(root, "part", id="P1")

    for measure_index in range(measure_count):
        measure = ET.SubElement(part, "measure", number=str(measure_index + 1))
        if measure_index == 0:
            attributes = ET.SubElement(measure, "attributes")
            _text(attributes, "divisions", _DIVISIONS)
            time = ET.SubElement(attributes, "time")
            _text(time, "beats", score.meter)
            _text(time, "beat-type", 4)
            clef = ET.SubElement(attributes, "clef")
            _text(clef, "sign", "TAB")
            _text(clef, "line", 5)
            staff = ET.SubElement(attributes, "staff-details")
            _text(staff, "staff-lines", 6)
            for index, pitch in enumerate(reversed(score.tuning), 1):
                tuning = ET.SubElement(staff, "staff-tuning", line=str(index))
                _pitch(tuning, pitch, "tuning-")
            if score.capo:
                _text(staff, "capo", score.capo)
            direction = ET.SubElement(measure, "direction")
            direction_type = ET.SubElement(direction, "direction-type")
            metronome = ET.SubElement(direction_type, "metronome")
            _text(metronome, "beat-unit", "quarter")
            _text(metronome, "per-minute", score.bpm)
            ET.SubElement(direction, "sound", tempo=str(score.bpm))
        for offset, name in sorted(chord_measures.get(measure_index, [])):
            direction = ET.SubElement(measure, "direction", placement="above")
            direction_type = ET.SubElement(direction, "direction-type")
            _text(direction_type, "words", clean(name))
            if offset:
                _text(direction, "offset", offset)

        previous_cursor = 0
        for voice, pieces in sorted(by_measure.get(measure_index, {}).items()):
            if previous_cursor:
                backup = ET.SubElement(measure, "backup")
                _text(backup, "duration", previous_cursor)
            cursor = 0
            for offset, length, tied_before, tied_after, first, last in pieces:
                if offset > cursor:
                    forward = ET.SubElement(measure, "forward")
                    _text(forward, "duration", offset - cursor)
                    _text(forward, "voice", voice)
                sources = [events[index][2] for index in range(first, last)]
                sources = [
                    source for source in sources if not (tied_before and source.technique == "dead")
                ]
                if not sources:
                    forward = ET.SubElement(measure, "forward")
                    _text(forward, "duration", length)
                    _text(forward, "voice", voice)
                for index, source in enumerate(sources):
                    note = ET.SubElement(measure, "note")
                    if index:
                        ET.SubElement(note, "chord")
                    if source.technique == "dead":
                        pitch = ET.SubElement(note, "unpitched")
                        _pitch(pitch, source.pitch, "display-")
                    else:
                        pitch = ET.SubElement(note, "pitch")
                        _pitch(pitch, source.pitch)
                    _text(note, "duration", length)
                    if tied_before:
                        ET.SubElement(note, "tie", type="stop")
                    if tied_after and source.technique != "dead":
                        ET.SubElement(note, "tie", type="start")
                    _text(note, "voice", voice)
                    if source.technique == "dead":
                        _text(note, "notehead", "x")
                    if (
                        tied_before
                        or tied_after
                        or source.string is not None
                        or (source.technique and not tied_before)
                        or (not tied_before and (starts[source.id] or stops[source.id]))
                    ):
                        notations = ET.SubElement(note, "notations")
                        if tied_before:
                            ET.SubElement(notations, "tied", type="stop")
                        if tied_after and source.technique != "dead":
                            ET.SubElement(notations, "tied", type="start")
                        if not tied_before:
                            for _, number in stops[source.id]:
                                ET.SubElement(notations, "slur", type="stop", number=number)
                            for _, number in starts[source.id]:
                                ET.SubElement(notations, "slur", type="start", number=number)
                        # One slide per string can be open at a time. End the old
                        # link first when a note is the middle of a slide chain.
                        if not tied_before and source.id in slide_stops:
                            ET.SubElement(notations, "slide", type="stop", number=str(source.string))
                        if not tied_after and source.id in slides:
                            ET.SubElement(notations, "slide", type="start", number=str(source.string))
                        if source.technique == "vibrato" and not tied_before:
                            ornaments = ET.SubElement(notations, "ornaments")
                            for action in ("start", "stop"):
                                ET.SubElement(ornaments, "wavy-line", type=action)
                        if source.string is not None or (
                            not tied_before
                            and (source.technique or starts[source.id] or stops[source.id])
                        ):
                            technical = ET.SubElement(notations, "technical")
                            if source.string is not None:
                                _text(technical, "string", source.string)
                                _text(technical, "fret", source.fret)
                            if not tied_before:
                                for tag, number in stops[source.id]:
                                    ET.SubElement(technical, tag, type="stop", number=number)
                                for tag, number in starts[source.id]:
                                    _text(
                                        technical,
                                        tag,
                                        "H" if tag == "hammer-on" else "P",
                                        type="start",
                                        number=number,
                                    )
                                if source.technique == "bend" and source.bend_semitones is not None:
                                    bend = ET.SubElement(technical, "bend")
                                    _text(bend, "bend-alter", f"{source.bend_semitones:g}")
                                elif source.technique == "palm_mute":
                                    _text(technical, "other-technical", "P.M.")
                                elif source.technique == "vibrato":
                                    _text(technical, "other-technical", "vibrato")
                    if source.technique == "palm_mute":
                        _text(ET.SubElement(note, "play"), "mute", "palm")
                cursor = offset + length
            previous_cursor = cursor

    if unassigned:
        warnings.append(f"{unassigned} 个音符未分配弦品，已保留音高和节奏但无法显示品位。")
    if "dead" in techniques:
        warnings.append("闷音以无音高的 x 符头及弦品标记表示；不同软件的六线谱显示可能不同。")
    if "palm_mute" in techniques:
        warnings.append("掌根闷音以 P.M. 和 palm 播放标记表示，播放效果取决于软件。")
    if omitted_legato:
        warnings.append(f"{omitted_legato} 个击弦或勾弦因量化或并发连线过多无法导出，请校对。")
    if chords:
        warnings.append("和弦名称以谱面文字保留，未转换为可移调的结构化和弦。")
    if quantized:
        warnings.append("节拍已量化至四分音符的 1/480；极短音符至少占一个单位。")
    if cleaned:
        warnings.append("标题或和弦名称中的非法 XML 字符已替换。")
    if score.beats:
        warnings.append("MusicXML 使用固定 BPM；原始节拍时间映射未导出。")
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if len(data) > _MAX_BYTES:
        raise ValueError("MusicXML 文件过大，超过导出限制")
    return data, warnings
