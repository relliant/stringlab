"""Merge per-string stroke evidence after pitch and fingering inference."""

from bisect import bisect_right
from collections import defaultdict
from uuid import uuid4

from ..domain.score import Note


def _shapes(score, shapes, attacks):
    # A printed octave may be a pair of isolated trailing digits. Require an
    # independent pitch match or identical repeats between two such matches.
    anchored = defaultdict(list)
    targets = {}
    for beat, (s, hi, lo, middle, quality) in sorted(shapes.items()):
        positions = {s: hi, s + 2: lo}
        if middle:
            positions[s + 1] = middle
        pitches = {score.tuning[k - 1] + score.capo + f: (k, f) for k, f in positions.items()}
        if any(n.technique != "dead" and n.pitch in pitches for n in attacks.get(beat, ())):
            targets[beat] = pitches
            anchored[tuple(pitches)].append(beat)
    for beat, (s, hi, lo, middle, quality) in shapes.items():
        if beat in targets or attacks.get(beat) or quality < 0.80:
            continue
        pitches = [score.tuning[s - 1] + score.capo + hi, score.tuning[s + 1] + score.capo + lo]
        if middle:
            pitches.append(score.tuning[s] + score.capo + middle)
        near = anchored[tuple(pitches)]
        k = bisect_right(near, beat)
        if 0 < k < len(near) and near[k] - near[k - 1] <= 1.25:
            targets[beat] = targets[near[k]]
    return targets


def apply(score, marks, shapes, section=None, *, audio=None, sweeps=None, evidence=None):
    """Respect fixed attacks, shortening only automatically inferred notation.

    Audio-only estimates never displace a pitched attack. The optional audio
    map holds measured start times. Visual marks are on the score's grid.
    """
    lo, hi = section or (0, score.duration)

    def fixed(n):
        return (
            n.locked
            or n.source == "manual"
            or n.visual_evidence in ("tip", "hand", "context")
            or not lo <= n.start < hi
            or n.technique == "dead"
        )

    starts = defaultdict(list)
    attacks = defaultdict(list)
    for n in sorted(score.notes, key=lambda v: v.beat):
        attacks[n.beat].append(n)
        if n.string:
            starts[n.string].append(n.beat)
    targets = _shapes(score, shapes, attacks)
    active = {}
    added = []
    removed = set()
    moved = 0
    clipped = 0
    skipped = 0
    origin = score.beats[0] if score.beats else 0
    quarter = 60 / score.bpm
    for beat in sorted(set(attacks) | set(marks) | set(targets)):
        active = {s: n for s, n in active.items() if n.beat + n.length > beat}
        group = attacks.get(beat, [])
        active.update({n.string: n for n in group if n.string})
        if beat not in marks and beat not in targets:
            continue
        t = audio[beat] if audio is not None else origin + beat * quarter
        if not max(0, lo) <= t < min(score.duration, hi):
            continue
        strings = marks.get(beat, set())
        pitches = targets.get(beat, {})
        protected = set(strings) | {s for s, _ in pitches.values()}

        def available(s, beat=beat):
            dates = starts[s]
            k = bisect_right(dates, beat)
            return dates[k] - beat if k < len(dates) else float("inf")

        def create(string, fret, length, dead, t=t, beat=beat, active=active):
            if len(score.notes) + len(added) - len(removed) >= 60000:
                return None
            end = min(score.duration, t + min(0.085 if dead else 0.22, length * quarter))
            if end <= t:
                return None
            n = Note(
                id="m" + uuid4().hex,
                beat=beat,
                length=length,
                start=t,
                end=end,
                string=string,
                fret=fret,
                pitch=score.tuning[string - 1] + score.capo + fret,
                technique="dead" if dead else None,
                technique_source="tab" if dead and audio is None else None,
                velocity=64 if dead else 82,
                confidence=0.44 if audio is not None else (0.86 if dead else 0.68),
                source="audio" if audio is not None else "vision",
            )
            if not dead:
                n.candidates = score.positions(n.pitch)
            added.append(n)
            active[string] = n
            return n

        def release(s, beat=beat, active=active):
            nonlocal clipped
            old = active.get(s)
            if old and old.beat < beat and not fixed(old):
                old.length = beat - old.beat
                del active[s]
                clipped += 1
            return s not in active

        for pitch, (string, fret) in pitches.items():
            match = next((n for n in group if n.pitch == pitch and n.technique != "dead"), None)
            if match and (fixed(match) or match.string == string):
                continue
            if not release(string):
                continue
            width = min(0.25, available(string))
            if match:
                if active.get(match.string) is match:
                    del active[match.string]
                match.string, match.fret = string, fret
                match.length = min(match.length, available(string))
                match.source, match.visual_evidence = "vision", None
                active[string] = match
                moved += 1
            else:
                create(string, fret, width, False)
        # Only corroborated sweeps can emit multiple strings. The ordinary
        # audio list is a ranked fallback if the whole shape is occupied.
        sweep = (sweeps or {}).get(beat, ()) if audio is not None else ()
        used = False
        # Never displace an attack or cut a still-audible string for a guess.
        order = dict.fromkeys((*sweep, *strings)) if audio is not None else sorted(strings)
        for string in order:
            if used and string not in sweep:
                break
            old = active.get(string)
            if old and (
                fixed(old) or (audio is not None and (old.beat == beat or old.end > t + 0.025))
            ):
                skipped += 1
                continue
            if old and old.beat == beat:
                # Preserve a middle note between two muted strings. The
                # octave pair can similarly be sounding across a middle X.
                options = [
                    p
                    for p in score.positions(old.pitch)
                    if p.string not in protected
                    and p.string not in active
                    and available(p.string) >= old.length
                ]
                duplicate = any(
                    n is not old and n.pitch == old.pitch and n.string not in strings for n in group
                )
                short = old.confidence < 0.68 and old.end - old.start <= 0.24 and old.technique is None
                if duplicate or (
                    short
                    and old.pitch not in pitches
                    and not (
                        len(strings) == 2
                        and max(strings) - min(strings) == 2
                        and any(min(strings) < p.string < max(strings) for p in options)
                    )
                ):
                    removed.add(old.id)
                elif options:
                    pos = min(options, key=lambda p: (abs(p.string - string), abs(p.fret - old.fret)))
                    old.string, old.fret = pos.string, pos.fret
                    old.source, old.visual_evidence = "audio", None
                    active[pos.string] = old
                    moved += 1
                else:
                    skipped += 1
                    continue
                del active[string]
            if not release(string):
                continue
            width = 0.125 if beat % 0.25 or beat + 0.125 in marks else 0.25
            mark = create(string, 0, min(width, available(string)), True)
            if audio is not None and mark:
                mark.technique_confidence = 0.60 if string in sweep else 0.44
                if (beat, string) in (evidence or {}):
                    mark.technique_source = "mute_model"
                    mark.technique_confidence = evidence[beat, string]
                if string not in sweep:
                    break
                used = True
    score.notes = sorted([n for n in score.notes if n.id not in removed] + added, key=lambda n: n.beat)
    dead = sum(n.technique == "dead" for n in added)
    if audio is not None and dead:
        inferred = sum(n.technique_source == "mute_model" for n in added)
        method = f"其中 {inferred} 个结合了逐弦模型。" if inferred else "扫弦范围按邻近指法推断。"
        score.warnings.append(
            f"音频检测到 {len({n.beat for n in added})} 次可能的闷音，共 {dead} 个弦上 X。{method}请校对。"
        )
    if audio is None and (added or moved or skipped):
        score.warnings.append(
            f"视频附谱识别到 {dead} 个弦上 X，补入 {len(added) - dead} 个八度或和弦音，调整 {moved} 个弦位。请核对。"
        )
        if removed or clipped or skipped:
            score.warnings.append(
                f"按附谱将 {len(removed)} 个冲突检出改为 X，缩短 {clipped} 个谱面延音，跳过 {skipped} 个占弦冲突。"
            )
    return dead
