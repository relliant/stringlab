"""Rank complete, collision-free fingerings without giving the LLM write access."""

import itertools
import re

from ..domain.legato import endpoints
from ..domain.score import STANDARD, Note, Score
from ..pipeline.fretting import assign
from . import phrase_ranker, qwen


def _fixed(note: Note) -> bool:
    return note.locked or note.source in ("manual", "vision")


def _window(score: Score, target: str):
    anchor = next((n for n in score.notes if n.id == target), None)
    if anchor is None:
        raise ValueError("音符不存在")
    if anchor.technique == "dead":
        raise ValueError("X 闷音没有固定音高，请直接选择琴弦")
    left = int(anchor.beat // score.meter) * score.meter
    ordered = sorted((n for n in score.notes if n.technique != "dead"), key=lambda n: (n.beat, n.pitch))
    right = left + 2 * score.meter
    notes = [n for n in ordered if left <= n.beat < right]
    if len(notes) > 48 or notes[-1].beat < left + score.meter:
        right = left + score.meter
        notes = [n for n in notes if n.beat < right]
    if len(notes) > 48:
        raise ValueError("本小节超过 48 个音，请使用单音校正")
    # Keep all externally sustained strings reserved, even beyond bar two.
    end = max(right, max(n.beat + n.length for n in notes))
    before = [n for n in ordered if n.beat < left]
    after = [n for n in ordered if n.beat >= right]
    boundary = [n for n in before if n.beat + n.length > left]
    boundary.extend(n for n in after if n.beat < end)
    linked = endpoints(score.notes)
    notes = [n.model_copy(update={"locked": True}) if n.id in linked else n for n in notes]
    return left, right, notes, boundary, before[-2:] + after[:2]


def _candidate(score, notes, boundary, style):
    work = [n.model_copy(update={"locked": _fixed(n)}) for n in notes]
    work.extend(n.model_copy(update={"locked": True}) for n in boundary)
    # Keep silent strings reserved locally. Never present their storage pitch
    # to the phrase ranker or include it in the language model prompt.
    end = max(n.beat + n.length for n in notes)
    work.extend(
        n
        for n in score.notes
        if n.technique == "dead" and n.beat < end and n.beat + n.length > notes[0].beat
    )
    local = score.model_copy(update={"notes": work, "warnings": []})
    costs = {}
    for note in notes:
        if _fixed(note):
            continue
        positions = score.positions(note.pitch)
        if style == "easy":
            costs[note.id] = {p.string: p.fret * 0.45 for p in positions}
        elif style == "original":
            costs[note.id] = {p.string: float(p.string != note.string) for p in positions}
        elif style in ("lower", "middle", "high"):
            center = {"lower": 4, "middle": 7, "high": 11}[style]
            costs[note.id] = {p.string: 0.4 * abs(p.fret - center) for p in positions}
    assign(
        local,
        preferences=costs,
        timbre_weight={"easy": 0.15, "comfort": 0.3, "original": 1.0, "tone": 2.0}.get(style, 0.6),
    )
    result = work[: len(notes)]
    # Never trade a previously playable note for an unassigned one.
    if any(old.string and not new.string for old, new in zip(notes, result)):
        return None
    return result


def _evidence(notes, boundary, capo):
    """Estimate simultaneous stretches separately from movement between attacks."""
    active = [n for n in boundary if n.string and n.beat < notes[0].beat]
    centers, shapes, probabilities = [], [], []
    span = switches = reach = 0
    last = {}
    for beat, group in itertools.groupby(notes, key=lambda n: n.beat):
        active = [n for n in active if n.beat + n.length > beat + 0.001]
        for n in group:
            if not n.string:
                continue
            active.append(n)
            if n.string_scores:
                probabilities.append(n.string_scores[n.string - 1])
            switches += last.get(n.pitch, n.string) != n.string
            last[n.pitch] = n.string
        frets = [n.fret for n in active if n.fret]
        if frets:
            span = max(span, max(frets) - min(frets))
            # Fraction of scale length, in thousandths. High frets are closer together.
            reach = max(reach, 2 ** (-(capo + min(frets)) / 12) - 2 ** (-(capo + max(frets)) / 12))
            centers.append((min(frets) + max(frets)) / 2)
        if len(active) >= 3:
            # Six-string voicing, low to high. x denotes a muted string.
            shape = {n.string: str(n.fret) for n in active}
            shapes.append("-".join(shape.get(s, "x") for s in range(6, 0, -1)))
    jumps = [abs(a - b) for a, b in itertools.pairwise(centers)]
    return {
        "span": span,
        "reach": round(reach * 1000),
        "jumps": sum(d > 3 for d in jumps),
        "maxJump": max(jumps, default=0),
        "top": max((n.fret or 0 for n in notes), default=0),
        "open": sum(n.fret == 0 for n in notes),
        "switch": switches,
        "tone": round(100 * sum(probabilities) / len(probabilities)) if probabilities else None,
        "shapes": list(dict.fromkeys(shapes))[:2],
    }


def _description(stats):
    return (
        f"最高 {stats['top']} 品，{stats['open']} 个空弦，最大同时按弦跨度 {stats['span']} 品，"
        f"估计跨 3 品以上换把 {stats['jumps']} 次。"
    )


def _alternatives(score, notes, boundary, goal):
    """Keep the same complete, feasible candidate set for training and inference."""
    labels = {
        "current": "当前指法",
        "original": "保留把位",
        "comfort": "减少换把",
        "easy": "低品优先",
        "middle": "中把位",
        "lower": "四品附近",
        "high": "高把位",
        "tone": "音色优先",
    }
    seen = set()
    for style in dict.fromkeys([goal, *labels]):
        proposed = notes if style == "current" else _candidate(score, notes, boundary, style)
        if proposed is None:
            continue
        positions = tuple((n.string, n.fret) for n in proposed)
        if positions in seen:
            continue
        seen.add(positions)
        yield labels[style], proposed


def advise(score: Score, req: qwen.Request):
    left, right, notes, boundary, neighbors = _window(score, req.note_id)
    alternatives, plans, evidence = [], {}, {}
    candidates = list(_alternatives(score, notes, boundary, req.goal))
    weights = None
    if req.goal == "original" and score.tuning == STANDARD and not score.capo and len(candidates) > 1:
        weights = phrase_ranker.load()
        if weights is not None:
            # Stable ties keep the pre-existing first option. Never splice two paths.
            candidates.sort(
                key=lambda item: float(
                    phrase_ranker.features(notes, item[1], boundary, neighbors) @ weights
                ),
                reverse=True,
            )
    for label, proposed in candidates:
        positions = tuple((n.string, n.fret) for n in proposed)
        code = f"p{len(plans)}"
        plans[code] = positions
        evidence[code] = _evidence(proposed, boundary, score.capo)
        changes = [
            {"note_id": n.id, "string": n.string, "fret": n.fret}
            for old, n in zip(notes, proposed)
            if old.string != n.string
        ]
        alternatives.append(
            {
                "id": code,
                "label": label if changes else "当前指法",
                "changes": changes,
                "summary": _description(evidence[code]),
            }
        )

    result = {
        "source": "local",
        "selected": "p0",
        "options": alternatives,
        "first_bar": left // score.meter + 1,
        "last_bar": right // score.meter,
        "notes": len(notes),
        "reason": alternatives[0]["summary"],
        "message": "",
    }
    if len(plans) == 1:
        result["message"] = "当前只有一种候选，保留现有指法。"
        result["status"] = "single_plan"
        return result

    if weights is not None:
        # Keep every option in the editor. Send the top three plus the existing
        # arrangement so that the reviewer can always leave the score unchanged.
        keep = [a["id"] for i, a in enumerate(alternatives) if i < 3 or not a["changes"]]
        plans = {k: plans[k] for k in keep}
        evidence = {k: evidence[k] for k in keep}
        result["local_ranked"] = True
        result["review_count"] = len(keep)

    def context(n):
        return [round(n.beat, 3), round(n.length, 3), n.pitch, n.string, n.fret, int(_fixed(n))]

    # For a long phrase compare only divergent positions plus fixed anchors.
    # All metrics and the selected plan still cover the complete window.
    indices = [
        i
        for i, n in enumerate(notes)
        if len(notes) <= 8 or _fixed(n) or len({plan[i] for plan in plans.values()}) > 1
    ]
    tone = {
        j: [round(100 * p) for p in notes[i].string_scores]
        for j, i in enumerate(indices)
        if notes[i].string_scores and not _fixed(notes[i])
    }

    chords = sorted(
        (
            c
            for c in score.chords
            if c.beat < right
            and re.fullmatch(r"[A-G][#b]?(?:m|maj|dim|aug|sus)?[0-9]*(?:/[A-G][#b]?)?", c.name)
        ),
        key=lambda c: c.beat,
    )
    prior = [c for c in chords if c.beat <= left][-1:]
    active = prior + [c for c in chords if c.beat > left][:15]
    payload = {
        "goal": req.goal,
        "meter": score.meter,
        "capo": score.capo,
        "tuning": score.tuning,
        "notes": [context(notes[i]) for i in indices],
        "neighbors": [context(n) for n in neighbors],
        "chords": [[c.beat, c.name] for c in active],
        "plans": {code: [plan[i] for i in indices] for code, plan in plans.items()},
        "evidence": evidence,
        "tonePct": tone,
    }
    try:
        choice = qwen.rank_phrase(payload)
        stats = evidence[choice.plan]
        reason = choice.reason
        # The remote prompt can omit identical notes. Quantities and absolute
        # claims must come from the complete local plan, including those notes.
        if re.search(
            r"[0-9零%％]|[一二三四五六七八九十]+\s*[次弦品个]|空弦|全是|没有|最高|最低", reason
        ):
            reason = (
                f"本机核对了整句 {len(notes)} 个音，其中 {stats['open']} 个空弦，"
                f"同音换弦 {stats['switch']} 次。"
            )
        result.update(source="qwen", selected=choice.plan, reason=reason)
    except qwen.Unavailable as exc:
        result["message"] = str(exc)
        result["status"] = exc.status
    return result
