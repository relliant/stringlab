"""Queue one isolated analysis process at a time; killing a job also stops its FFmpeg children."""

import asyncio
import os
import signal
import sys
import traceback

from . import store
from .domain.legato import LEGATO, endpoints, reserved
from .domain.score import Score
from .pipeline import media


class Cancelled(Exception):
    pass


def merge_region(current: Score, candidate: Score, region):
    import numpy as np

    from .pipeline.fretting import assign

    lo, hi = region

    # Keep the tempo map, everything outside the selection, and hand edits in it.
    def beat(t):
        b = current.beats
        if len(b) > 1 and b[0] <= t <= b[-1]:
            return float(np.interp(t, b, np.arange(len(b))))
        if b and t > b[-1]:
            return len(b) - 1 + (t - b[-1]) * current.bpm / 60
        return max(0, (t - (b[0] if b else 0)) * current.bpm / 60)

    preserve = reserved(current.notes, lo, hi)
    kept = [n for n in current.notes if n.id in preserve]
    from bisect import bisect_left
    from collections import defaultdict
    from uuid import uuid4

    locked = {n.id: n.locked for n in kept}
    edited = {n.id: n.start for n in kept if lo <= n.start < hi or n.locked or n.source == "manual"}
    anchors = defaultdict(list)
    for n in sorted(kept, key=lambda x: x.start):
        if n.id in edited and n.technique != "dead":
            anchors[n.pitch].append(n.start)
        n.locked = True
    incoming = []
    from .pipeline.transcribe import rapid_notes

    pitched = [n for n in candidate.notes if n.technique != "dead"]
    rapid = rapid_notes([(n.start, n.end) for n in pitched])
    occupied = defaultdict(list)
    for n in kept:
        if n.string:
            occupied[n.string].append((n.beat, n.beat + n.length))
    for n in candidate.notes:
        if n.technique != "dead" or not lo <= n.start < hi:
            continue
        n.beat = round(beat(n.start) * 8) / 8
        if any(a < n.beat + n.length and b > n.beat for a, b in occupied[n.string]):
            continue
        if n.id in locked:
            n.id = "r" + uuid4().hex
        n.pitch = current.tuning[n.string - 1] + current.capo
        n.candidates = []
        n.string_scores = None
        occupied[n.string].append((n.beat, n.beat + n.length))
        incoming.append(n)
    for index, n in enumerate(pitched):
        if not lo <= n.start < hi or (n.id in edited and abs(edited[n.id] - n.start) <= 0.05):
            continue
        starts = anchors[n.pitch]
        i = bisect_left(starts, n.start - 0.05)
        if i < len(starts) and starts[i] <= n.start + 0.05:
            continue
        if n.id in locked:
            n.id = "r" + uuid4().hex
        grid = 8 if index in rapid else 4
        n.beat = round(beat(n.start) * grid) / grid
        n.length = max(1 / grid, round(beat(n.end) * grid) / grid - n.beat)
        if n.technique in LEGATO or n.slide_to or n.technique_source == "tab":
            n.technique = n.legato_from = n.technique_confidence = None
            n.technique_source = n.slide_to = n.bend_semitones = None
        n.string = n.fret = n.visual_evidence = None
        if current.tuning != candidate.tuning or current.capo != candidate.capo:
            n.string_scores = None
        n.source = "audio"
        incoming.append(n)
    current.notes = sorted([*kept, *incoming], key=lambda n: n.beat)
    current.warnings = candidate.warnings.copy()
    if current.track != candidate.track:
        current.track = "mixed"
    assign(current)
    for n in kept:
        n.locked = locked[n.id]
    return current


def video_assist(score, video, opt, progress):
    # Optional inference is transactional. A failed decode or tracker must
    # never discard a finished transcription or save half an exchange.
    try:
        import cv2

        from .pipeline.vision import apply_visual

        cv2.setNumThreads(1)  # isolated analysis worker
        trial = score.model_copy(deep=True)
        if opt.corners:
            progress(87, "对照起音前后的指尖与把位")
            count = apply_visual(
                trial, video, opt.corners, opt.reference_fret, opt.span, section=opt.section
            )
            trial.warnings.append(f"{count} 个音符获得多帧视频支持，其余指法保留原推断。")
        else:
            from .pipeline.video_phrase import apply_automatic

            progress(81, "核对视频中的指板方向与弦序")
            supported, frames, changed = apply_automatic(
                trial, video, section=opt.section, progress=progress
            )
            if supported:
                trial.warnings.append(f"自动定位指板后，{supported} 个音符获得多帧视频支持。")
            if changed:
                trial.warnings.append(
                    f"根据 {frames} 帧按弦手把位调整了 {changed} 个音符的弦品，具体按弦仍需核对。"
                )
            elif not supported:
                trial.warnings.append(
                    "未找到足以调整指法的视频证据，保留音频推断。可在分析中校准指板。"
                )
        return Score.model_validate_json(trial.model_dump_json())
    except Cancelled:
        raise
    except Exception:  # noqa: BLE001 - isolate optional native trackers from audio analysis
        traceback.print_exc()
        score.warnings.append("视频辅助未完成，已保留原有指法。请检查视频或重新校准。")
        return score


def stroke_assist(score, guitar, video, section, progress, *, covered=None):
    from .pipeline import mutes, strokes

    read_tab = False
    frames = []
    if video:
        try:
            from .pipeline import tab_mutes

            # Include adjacent measures to estimate the display phase even
            # during a short selection. Restrict all changes to the selection.
            margin = 3 * score.meter * 60 / score.bpm
            lo, hi = section or (0, score.duration)
            start = max(0, lo - margin) + score.video_offset
            end = min(score.duration, hi + margin) + score.video_offset

            def report(fraction):
                progress(91 + int(3 * fraction), "核对附谱的闷音、八度和演奏技巧")

            frames = list(tab_mutes.views(video, start, end, report))
            marks, shapes = tab_mutes.decode(frames, score)
            if marks or shapes:
                trial = score.model_copy(deep=True)
                strokes.apply(trial, marks, shapes, section)
                score = Score.model_validate_json(trial.model_dump_json())
                read_tab = bool(marks)
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001 - video overlays are optional
            traceback.print_exc()
            score.warnings.append("画面附谱未能读取，改用音频检测闷音。")
    try:
        trial = score.model_copy(deep=True)
        mutes.apply(
            trial,
            guitar,
            section,
            detect_x=not read_tab,
            progress=lambda f: progress(94 + int(2 * f), "辨别 X 闷音和掌根闷奏"),
        )
        score = Score.model_validate_json(trial.model_dump_json())
    except Cancelled:
        raise
    except Exception:  # noqa: BLE001 - retain all previous detections
        traceback.print_exc()
        score.warnings.append("音频闷音检测失败，已保留原谱。")
    if frames:
        try:
            from .pipeline import tab_apply

            progress(95, "用音高和占弦情况核对附谱技巧")
            symbols = tab_mutes.techniques(frames, score)
            if symbols:
                trial = score.model_copy(deep=True)
                if tab_apply.apply(trial, symbols, guitar, section):
                    score = Score.model_validate_json(trial.model_dump_json())
                    if covered is not None:
                        covered.update(tab_mutes.legato_coverage(frames, score))
        except Cancelled:
            raise
        except Exception:  # noqa: BLE001 - retain successful strokes and pitches
            traceback.print_exc()
            score.warnings.append("附谱技巧未能确认，保留已有弦品与闷音。")
    return score


def process(pid, run):
    def check(c):
        p = store.fetch(c, pid)
        if p["run"] != run or p["status"] != "running":
            raise Cancelled()
        return p

    def progress(value, message):
        with store.db(True) as c:
            check(c)
            store.update(c, pid, progress=value, message=message)

    with store.db() as c:
        p = check(c)
        current = store.score_at(c, pid, p["rev"]) if p["rev"] else None
    opt = store.Options.model_validate(p["options"])
    folder = store.DATA / pid
    progress(4, "解码音视频")
    wav, side = media.unpack(folder, p["paired"])
    guitar = wav
    guitar_bus = None
    warnings = []
    if opt.separate:
        from .pipeline.separation import separate

        def report(fraction, message):
            progress(10 + int((85 if opt.stems_only else 24) * fraction), message)

        tracks, notices = separate(wav, report)
        if opt.stems_only:
            with store.db(True) as c:
                check(c)
                store.update(c, pid, status="ready", progress=100, message="音轨分离完成")
            return
        if opt.track not in tracks:
            raise ValueError("主奏与叠录模型不可用，已保留六条乐器轨。请安装有效权重或改选合并吉他。")
        guitar = tracks[opt.track]
        if opt.track == "lead":
            guitar_bus = tracks["guitar"]
        warnings.extend(notices)
        if opt.track == "guitar":
            warnings.append("吉他分轨可能合并多把吉他或残留其他乐器。")
        if opt.track == "overdub" and p["video"]:
            warnings.append("叠录可能与画面中的演奏不同，弦品仅使用音频推断。")
    progress(35, "正在加载音符模型")
    from .pipeline.transcribe import analyze

    score = analyze(
        wav,
        guitar,
        title=p["title"],
        mode=opt.mode,
        tuning=opt.tuning,
        capo=opt.capo,
        bpm=opt.bpm,
        meter=opt.meter,
        offset=opt.offset,
        string_model=opt.string_model,
        polyphonic_model=opt.polyphonic_model,
        guitar_bus=guitar_bus,
        defer_legato=True,
        progress=progress,
    )
    score.track = opt.track
    synced = not p["paired"] or opt.video_offset is not None
    score.video_offset = opt.video_offset or 0
    if p["paired"] and opt.video_offset is None:
        if side:
            from .pipeline.vision import align

            progress(80, "匹配音视频时间")
            offset, confidence = align(side, wav)
            if confidence >= 0.65:
                score.video_offset = offset
                synced = True
        if not synced:
            warnings.append("未确认音视频同步，请手动调整视频偏移后再做视觉校正。")
    if opt.section and current:
        # Merge first so that visual reservations include locked and out-of-region notes.
        current.video_offset = score.video_offset
        score = merge_region(current, score, opt.section)
    linked = endpoints(score.notes) if opt.section else set()
    temporary = {n.id for n in score.notes if n.id in linked and not n.locked}
    for note in score.notes:
        if note.id in temporary:
            note.locked = True
    video = None
    if opt.track != "overdub" and p["video"] and synced and (opt.corners or opt.auto_fretboard):
        video = folder / "video.mp4"
        score = video_assist(score, video, opt, progress)
    covered = set()
    score = stroke_assist(score, guitar, video, opt.section, progress, covered=covered)
    from .pipeline import legato

    progress(96, "核对逐弦起音和击勾弦连接")
    trial = score.model_copy(deep=True)
    try:
        legato.apply(trial, guitar, opt.section, covered=covered)
        score = Score.model_validate_json(trial.model_dump_json())
    except Cancelled:
        raise
    except Exception:  # noqa: BLE001 - keep all pitches and mutes if the optional pass fails
        traceback.print_exc()
        score.warnings.append("击勾弦检测失败，已保留原谱。")
    for note in score.notes:
        if note.id in temporary:
            note.locked = False
    score.warnings.extend(warnings)
    score.warnings = score.warnings[:100]
    progress(96, "保存谱面与候选")
    score = Score.model_validate_json(score.model_dump_json())
    with store.db(True) as c:
        p = check(c)
        rev = store.record(c, pid, score, "analysis")
        store.update(
            c,
            pid,
            status="ready",
            progress=100,
            message="分析完成",
            rev=p["rev"] or rev,
            pending=rev if p["rev"] else 0,
            duration=score.duration,
        )


def finish_error(pid, run, message):
    with store.db(True) as c:
        p = store.fetch(c, pid)
        if p["run"] == run and p["status"] == "running":
            store.update(c, pid, status="failed", message=message)


async def supervise():
    import fcntl
    from contextlib import suppress

    with (store.DATA / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with store.db(True) as c:
            c.execute("UPDATE projects SET status='queued',message='重新排队' WHERE status='running'")
        while True:
            with store.db(True) as c:
                row = c.execute(
                    "SELECT id,run FROM projects WHERE status='queued' ORDER BY updated LIMIT 1"
                ).fetchone()
                if row:
                    pid, run = row
                    store.update(c, pid, status="running", message="准备音频")
            if not row:
                await asyncio.sleep(0.6)
                continue
            proc = None
            try:
                env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN_")}
                env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2")
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "backend.app.worker",
                    pid,
                    str(run),
                    cwd=store.ROOT,
                    env=env,
                    start_new_session=True,
                )
                while proc.returncode is None:
                    await asyncio.sleep(0.4)
                    with store.db() as c:
                        p = store.fetch(c, pid)
                    if p["run"] != run or p["status"] == "cancelled":
                        break
            finally:
                if proc and proc.returncode is None:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), 4)
                    except TimeoutError:
                        with suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        await proc.wait()
                finish_error(pid, run, "分析进程中断，请重试")
                from .pipeline.separation import cleanup

                cleanup(store.DATA / pid)
                store.trim_cache()


if __name__ == "__main__":
    pid, run = sys.argv[1], int(sys.argv[2])
    try:
        process(pid, run)
    except Cancelled:
        pass
    except Exception as error:  # noqa: BLE001 - isolate model errors at the process boundary
        traceback.print_exc()
        msg = (
            str(error)[:140]
            if type(error) is ValueError
            else f"分析失败（{type(error).__name__}），请检查后端日志"
        )
        finish_error(pid, run, msg)
