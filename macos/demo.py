"""Create the bundled original study with StringLab's real GP5 exporter."""

import sys
from pathlib import Path

from backend.app.domain.score import Chord, Note, Score
from backend.app.exporters import render


def study(title, progression, pattern, meter, bpm):
    voicings = {
        "C": (0, 1, 0, 2, 3, None),
        "Am": (0, 1, 2, 2, 0, None),
        "G": (3, 0, 0, 0, 2, 3),
        "Em": (0, 0, 0, 2, 2, 0),
        "F": (1, 1, 2, 3, 3, 1),
        "Dm": (1, 3, 2, 0, None, None),
        "D": (2, 3, 2, 0, None, None),
    }
    names = progression.split()
    song = Score(title=title, duration=len(names) * meter * 60 / bpm, bpm=bpm, meter=meter)
    for bar, name in enumerate(names):
        song.chords.append(Chord(beat=bar * meter, name=name))
        shape = voicings[name]
        bass = max(i + 1 for i, f in enumerate(shape) if f is not None)
        for k, index in enumerate(pattern[bar % len(pattern)]):
            string = index or bass
            beat = bar * meter + k / 2
            fret = shape[string - 1]
            song.notes.append(
                Note(
                    id=f"n{len(song.notes)}",
                    beat=beat,
                    length=0.5,
                    start=beat * 60 / bpm,
                    end=(beat + 0.5) * 60 / bpm,
                    pitch=song.tuning[string - 1] + fret,
                    string=string,
                    fret=fret,
                    velocity=98 if k == 0 else 76,
                )
            )
    return song


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(exist_ok=True)
    examples = {
        "demo.gp5": study(
            "First Light",
            "C Am F G Em Am Dm G C F G C",
            [[0, 3, 2, 3, 1, 2, 3, 2], [0, 2, 3, 1, 2, 3, 2, 1]],
            4,
            84,
        ),
        "waltz.musicxml": study(
            "摇曳 · 三拍圆舞曲",
            "Am Dm G C Dm Am Em Am",
            [[0, 3, 2, 1, 2, 3], [0, 2, 1, 3, 1, 2]],
            3,
            90,
        ),
        "tide.mid": study(
            "潮汐 · 琶音练习",
            "Em G C D Em Am D Em",
            [[0, 3, 2, 1, 3, 2, 1, 2], [0, 1, 2, 3, 4, 3, 2, 3]],
            4,
            108,
        ),
        "summer.pdf": study("夏风 · 和弦转换", "G D Em C G Am D G", [[0, 3, 2, 1, 0, 1, 2, 3]], 4, 76),
    }
    for filename, score in examples.items():
        (directory / filename).write_bytes(render(score, filename.split(".")[1])[0])
