"""Printable, beat-labelled guitar tablature exports.

Beat positions and durations are in quarter-note beats.  Exports are deliberately
bounded: unusually large scores raise ValueError instead of exhausting memory.
"""

import math
import unicodedata
from collections import defaultdict
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

from ..domain.score import Score
from ._legato import resolve

_MAX_EVENTS = 12000
_MAX_BARS = 2048
_MAX_COLUMNS = 16000
_MAX_CELL = 512
_MAX_PAGES = 300
_MAX_OUTPUT = 8 * 1024 * 1024
_FONT = "STSong-Light"


def _number(value: float) -> str:
    return format(value, ".12g")


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _clean(text: str) -> str:
    # A score title or chord is user input, and must not inject tablature rows.
    return "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)


def _prepare(score: Score):
    if len(score.notes) + len(score.chords) > _MAX_EVENTS:
        raise ValueError(f"谱面事件过多，最多支持 {_MAX_EVENTS} 个音符和和弦")
    warnings = []
    legato, slides = resolve(score.notes, warnings)
    events = defaultdict(lambda: [[], []])
    unassigned = 0
    max_beat = 0.0
    for note in score.notes:
        max_beat = max(max_beat, note.beat + note.length)
        if note.string is None:
            unassigned += 1
        else:
            events[note.beat][0].append(note)
    for chord in score.chords:
        max_beat = max(max_beat, chord.beat)
        events[chord.beat][1].append(chord)
    last_start = max(events, default=0.0)
    bars = max(1, math.ceil(max_beat / score.meter), int(last_start // score.meter) + 1)
    if bars > _MAX_BARS:
        raise ValueError(f"谱面过长，最多支持 {_MAX_BARS} 小节")
    if len(events) + bars > _MAX_COLUMNS:
        raise ValueError("谱面时间位置过多，无法安全导出")

    if unassigned:
        warnings.append(f"{unassigned} 个音符未分配弦品，未显示在六线谱中，请先校对。")
    warnings.append("节奏以拍位和每个音符的拍数表示，未绘制传统符干；媒体时间和力度未导出。")
    if score.beats:
        warnings.append("未导出变速节拍时间映射；谱面拍位按原始数据显示。")

    by_bar = defaultdict(list)
    conflicts = False
    for beat, (notes, chords) in sorted(events.items()):
        strings = [[] for _ in range(6)]
        lengths = []
        for note in sorted(notes, key=lambda n: (n.string, n.fret, n.id)):
            mark = "x" if note.technique == "dead" else str(note.fret)
            if note.technique == "palm_mute":
                mark += "(PM)"
            elif note.technique == "vibrato":
                mark += "~"
            elif note.id in slides:
                mark += "/" if slides[note.id].fret > note.fret else "\\"
            elif note.technique == "bend" and note.bend_semitones is not None:
                mark += f"b+{_number(note.bend_semitones)}"
            elif note.id in legato:
                mark = ("H" if note.technique == "hammer" else "P") + mark
            strings[note.string - 1].append(mark)
            lengths.append(f"{note.string}={_number(note.length)}")
        conflicts |= any(len(s) > 1 for s in strings)
        cells = [_number(beat + 1), "/".join(_clean(c.name) for c in chords), ",".join(lengths)] + [
            ",".join(s) for s in strings
        ]
        if any(len(cell) > _MAX_CELL for cell in cells):
            raise ValueError("同一拍的事件过多，无法安全排版")
        by_bar[int(beat // score.meter)].append(cells)
    if conflicts:
        warnings.append("同一拍同一弦存在多个音符，以逗号分隔，请校对冲突。")
    return bars, by_bar, warnings


def _metadata(score: Score) -> list[str]:
    return [
        f"标题: {_clean(score.title)}",
        f"速度: {_number(score.bpm)} BPM   拍号: {score.meter}/4   Capo: {score.capo}",
        "调弦（1弦至6弦，MIDI）: " + " ".join(map(str, score.tuning)),
        "拍位从 1 开始；时值中的“弦=拍数”表示该音符持续的四分音符拍数。",
        "x 表示闷音；(PM) 表示有音高的掌根闷音；H/P 表示连接到该音的击弦/勾弦。",
        "品位后的 / 表示上滑，\\ 表示下滑，均滑至同弦下一音。b+ 后为推弦的半音数，~ 表示揉弦。",
    ]


def _segments(bars, by_bar):
    """Yield manageable groups of columns, preserving bar and beat boundaries."""
    for bar in range(bars):
        columns = by_bar.get(bar, []) or [["", "", ""] + [""] * 6]
        group = []
        size = 0
        for col in columns:
            # Cap groups by estimated width; very wide individual cells remain intact.
            width = max(_width(c) for c in col) + 3
            if group and (size + width > 85 or len(group) == 12):
                yield bar + 1, group
                group, size = [], 0
            group.append(col)
            size += width
        if group:
            yield bar + 1, group


def txt(score: Score) -> tuple[bytes, list[str]]:
    """Return UTF-8 tablature and warnings; raises ValueError on size limits."""
    bars, by_bar, warnings = _prepare(score)
    out = BytesIO()

    def write(text):
        data = text.encode("utf-8")
        if out.tell() + len(data) > _MAX_OUTPUT:
            raise ValueError("文本导出超过大小限制")
        out.write(data)

    write("\n".join(_metadata(score) + ["提示: " + warning for warning in warnings]) + "\n\n")
    labels = ["拍位 ", "和弦 ", "时值 ", "1弦  ", "2弦  ", "3弦  ", "4弦  ", "5弦  ", "6弦  "]
    for bar, columns in _segments(bars, by_bar):
        write(f"第 {bar} 小节\n")
        widths = [max(_width(c) for c in col) + 3 for col in columns]
        for row, label in enumerate(labels):
            cells = []
            for col, width in zip(columns, widths):
                value = col[row]
                fill = "-" if row >= 3 else " "
                cells.append(value + fill * (width - _width(value)))
            write(label + "|" + "".join(cells) + "|\n")
        write("\n")
    return out.getvalue(), warnings


def pdf(score: Score) -> tuple[bytes, list[str]]:
    """Return an A4 PDF and warnings; raises ValueError on size limits."""
    bars, by_bar, warnings = _prepare(score)
    if _FONT not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(_FONT))
    out = BytesIO()
    page_width, page_height = A4
    document = canvas.Canvas(out, pagesize=A4, pageCompression=1)
    document.setTitle(_clean(score.title))
    left, right = 40, page_width - 40
    y = page_height - 42
    pages = 1

    def new_page():
        nonlocal y, pages
        if pages >= _MAX_PAGES:
            raise ValueError(f"PDF 超过 {_MAX_PAGES} 页限制")
        document.showPage()
        pages += 1
        y = page_height - 42

    def line(text, size=9):
        nonlocal y
        # Wrap based on actual CID font width, including arbitrary user text.
        part = ""
        for char in text:
            if part and pdfmetrics.stringWidth(part + char, _FONT, size) > right - left:
                if y < 45:
                    new_page()
                document.setFont(_FONT, size)
                document.drawString(left, y, part)
                y -= 15
                part = ""
            part += char
        if y < 45:
            new_page()
        document.setFont(_FONT, size)
        document.drawString(left, y, part)
        y -= 15

    for text in _metadata(score) + ["提示: " + warning for warning in warnings]:
        line(text)
    y -= 10
    # Further split text-oriented segments using real PDF font metrics.
    for bar, columns in _segments(bars, by_bar):
        groups = []
        group = []
        used = 0
        available = right - left - 48
        for col in columns:
            width = max(pdfmetrics.stringWidth(c, _FONT, 8) for c in col) + 12
            if width > available:
                raise ValueError("单个拍位的内容过宽，无法打印；请减少同时发生的事件")
            if group and used + width > available:
                groups.append(group)
                group, used = [], 0
            group.append((col, width))
            used += width
        if group:
            groups.append(group)
        for group in groups:
            if y - 120 < 40:
                new_page()
            document.setFont(_FONT, 9)
            document.drawString(left, y, f"第 {bar} 小节")
            y -= 17
            labels = ["拍位", "和弦", "时值", "1", "2", "3", "4", "5", "6"]
            document.setFont(_FONT, 8)
            for row, label in enumerate(labels):
                document.drawString(left, y - row * 12, label)
            start = left + 40
            end = start + sum(width for _, width in group)
            document.setLineWidth(0.5)
            for row in range(3, 9):
                row_y = y - row * 12 + 3
                document.line(start, row_y, end, row_y)
            document.line(start, y - 33, start, y - 93)
            document.line(end, y - 33, end, y - 93)
            x = start
            for col, width in group:
                for row, value in enumerate(col):
                    if not value:
                        continue
                    value_width = pdfmetrics.stringWidth(value, _FONT, 8)
                    if row >= 3:
                        document.setFillColorRGB(1, 1, 1)
                        document.rect(x + 3, y - row * 12 - 1, value_width + 4, 10, fill=1, stroke=0)
                        document.setFillColorRGB(0, 0, 0)
                    document.drawString(x + 5, y - row * 12, value)
                x += width
            y -= 125
    document.save()
    if out.tell() > _MAX_OUTPUT:
        raise ValueError("PDF 导出超过大小限制")
    return out.getvalue(), warnings
