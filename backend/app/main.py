import asyncio
import shutil
import time
import uuid
from contextlib import asynccontextmanager, suppress
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import store, worker
from .domain.legato import validate_edit
from .domain.score import Score
from .pipeline import separation
from .pipeline.media import probe
from .services import phrase, qwen


@asynccontextmanager
async def lifespan(app):
    store.setup()
    queue = asyncio.create_task(worker.supervise())
    try:
        yield
    finally:
        queue.cancel()
        with suppress(asyncio.CancelledError):
            await queue


app = FastAPI(title="StringLab", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
)


@app.middleware("http")
async def same_site(request: Request, call_next):
    origin = request.headers.get("origin")
    if (
        request.method not in ("GET", "HEAD")
        and origin
        and urlsplit(origin).netloc != request.headers.get("host")
    ):
        return JSONResponse({"detail": "请通过本机工作台操作"}, 403)
    if int(request.headers.get("content-length", "0")) > (2 * store.MAX_MB + 1) * 1024**2:
        return JSONResponse({"detail": "上传超过大小限制"}, 413)
    return await call_next(request)


@app.exception_handler(KeyError)
async def not_found(request, exc):
    return JSONResponse({"detail": exc.args[0]}, 404)


@app.exception_handler(ValueError)
async def invalid(request, exc):
    detail = "请检查输入参数" if isinstance(exc, ValidationError) else str(exc)
    return JSONResponse({"detail": detail}, 422)


@app.get("/api/example.wav")
def example():
    from .demo import study

    return Response(study(), media_type="audio/wav")


@app.get("/api/status")
def status():
    from .pipeline import attacks, mute_model, overdrive, polyphonic, string_context, timbre
    from .services import phrase_ranker

    return {
        "phrase_ranker": phrase_ranker.load() is not None,
        "mute_model": mute_model.load() is not None,
        "attack_model": attacks.load() is not None,
        "polyphonic_model": polyphonic.load() is not None,
        "string_model": timbre.available(),
        "string_context_model": string_context.load() is not None,
        "drive_model": overdrive.load() is not None,
        "qwen": qwen.configured(),
        "demucs": bool(find_spec("demucs")),
        "layer_model": separation.layer_available(),
        "mono_model": separation.mono_available(),
        "tracking_model": separation.tracking_available(),
        "limit": store.MAX_MB,
        "free_gb": round(shutil.disk_usage(store.DATA).free / 2**30, 1),
    }


@app.post("/api/doctor")
def doctor():
    return qwen.diagnose()


@app.get("/api/projects")
def index():
    with store.db() as c:
        return [
            store.fetch(c, row[0]) for row in c.execute("SELECT id FROM projects ORDER BY updated DESC")
        ]


def upload(item: UploadFile, dest: Path):
    if not item.size or item.size > store.MAX_MB * 1024**2:
        raise ValueError(f"单文件须在 {store.MAX_MB} MB 以内且非空")
    store.space(store.DATA, item.size)
    with dest.open("xb") as f:
        shutil.copyfileobj(item.file, f, 1024 * 1024)
    return probe(dest)


@app.post("/api/projects", status_code=201)
def create(file: UploadFile, audio: UploadFile | None = None, options: str = Form("{}")):
    opt = store.Options.model_validate_json(options)
    pid = uuid.uuid4().hex
    folder = store.DATA / pid
    folder.mkdir(mode=0o700)
    try:
        duration, video, sound = upload(file, folder / "source")
        if audio:
            if not video:
                raise ValueError("请先选择视频，再另配音轨")
            duration, _, sound = upload(audio, folder / "paired")
        if not sound:
            raise ValueError("媒体没有可用的音轨")
        title = (
            "".join(x for x in Path(file.filename or "未命名").stem if x.isprintable())[:128]
            or "未命名"
        )
        with store.db(True) as c:
            now = time.time()
            c.execute(
                "INSERT INTO projects(id,title,video,paired,created,updated,options,duration) VALUES(?,?,?,?,?,?,?,?)",
                (pid, title, bool(video), bool(audio), now, now, opt.model_dump_json(), duration),
            )
            return store.fetch(c, pid)
    except Exception:
        # This directory was allocated exclusively to this incomplete upload.
        shutil.rmtree(folder, ignore_errors=True)
        raise


@app.get("/api/projects/{pid}")
def detail(pid: str, rev: int | None = None):
    with store.db() as c:
        p = store.fetch(c, pid)
        folder = store.DATA / pid
        stems, p["stem_warnings"] = separation.available(folder)
        p["assets"] = [f for f in ASSETS if (folder / f).is_file()] + list(stems)
        p["score"] = store.score_at(c, pid, rev or p["rev"]) if (rev or p["rev"]) else None
        p["history"] = [
            dict(row)
            for row in c.execute(
                "SELECT rev,source,created,json_extract(data,'$.track') AS track "
                "FROM versions WHERE id=? ORDER BY rev DESC",
                (pid,),
            )
        ]
        return p


@app.post("/api/projects/{pid}/calibration")
def calibration(pid: str):
    """Suggest a first-frame calibration, without updating project options."""
    import cv2

    from .pipeline.calibration import detect_board

    with store.db() as c:
        p = store.fetch(c, pid)
        if p["status"] in store.BUSY:
            raise HTTPException(409, "正在分析中")
        if not p["video"]:
            raise HTTPException(422, "此作品没有视频")
    cap = cv2.VideoCapture(str(store.DATA / pid / "video.mp4"))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise HTTPException(422, "无法读取视频首帧")
    return {"suggestion": detect_board(frame)}


@app.post("/api/projects/{pid}/retry")
def retry(pid: str, opts: store.Options):
    if opts.corners:
        from .pipeline.vision import _calibration

        _calibration(opts.corners, opts.reference_fret, opts.span)
    with store.db(True) as c:
        p = store.fetch(c, pid)
        if p["status"] in store.BUSY:
            raise HTTPException(409, "正在分析中")
        if opts.section and (not p["rev"] or opts.section[1] > p["duration"] + 0.01):
            raise ValueError("请选择原曲范围内的小节")
        store.update(
            c,
            pid,
            options=opts.model_dump_json(),
            run=p["run"] + 1,
            progress=0,
            message="等待分析",
            status="queued",
        )
        return store.fetch(c, pid)


@app.post("/api/projects/{pid}/cancel")
def cancel(pid: str):
    with store.db(True) as c:
        p = store.fetch(c, pid)
        if p["status"] in store.BUSY:
            store.update(c, pid, status="cancelled", message="已取消")
        return store.fetch(c, pid)


@app.post("/api/projects/{pid}/playhead")
def mark(pid: str, seconds: float):
    with store.db(True) as c:
        p = store.fetch(c, pid)
        if 0 <= seconds <= p["duration"]:
            c.execute("UPDATE projects SET playhead=? WHERE id=?", (seconds, pid))
    return {"ok": True}


def check_base(c, pid, base):
    p = store.fetch(c, pid)
    if p["rev"] != base:
        raise HTTPException(409, "有新版本，请刷新后再编辑")
    return p


@app.put("/api/projects/{pid}/score")
def save(pid: str, base: int, score: Score):
    with store.db(True) as c:
        p = check_base(c, pid, base)
        if not base or abs(p["duration"] - score.duration) > 0.01:
            raise ValueError("媒体长度不符")
        # Preserve the picking order within each quantized chord. A fingering
        # edit or undo must not reorder a descending stroke by pitch.
        score.notes.sort(key=lambda n: n.beat)
        validate_edit(score.notes, store.score_at(c, pid, base).notes)
        occupied = {}
        for n in score.notes:
            if n.string:
                if occupied.get(n.string, 0) > n.beat + 0.001:
                    raise ValueError("同一根弦上有重叠音符，请调整时值或指法")
                occupied[n.string] = n.beat + n.length
            n.candidates = [] if n.technique == "dead" else score.positions(n.pitch)
        rev = store.record(c, pid, score, "manual")
        store.update(c, pid, rev=rev, title=score.title)
    return {"rev": rev}


@app.post("/api/projects/{pid}/restore/{rev}")
def restore(pid: str, rev: int, base: int):
    with store.db(True) as c:
        p = check_base(c, pid, base)
        score = store.score_at(c, pid, rev)
        new = store.record(c, pid, score, "restore")
        store.update(
            c, pid, rev=new, title=score.title, pending=0 if rev == p["pending"] else p["pending"]
        )
        return {"rev": new}


@app.post("/api/projects/{pid}/advice")
def advice(pid: str, req: qwen.Request, base: int):
    with store.db() as c:
        check_base(c, pid, base)
        score = store.score_at(c, pid, base)
    return qwen.advise(score, req)


@app.post("/api/projects/{pid}/phrase-advice")
def phrase_advice(pid: str, req: qwen.Request, base: int):
    with store.db() as c:
        check_base(c, pid, base)
        score = store.score_at(c, pid, base)
    result = phrase.advise(score, req)
    # No open DB transaction during inference. Discard a stale reply after a concurrent save.
    with store.db() as c:
        check_base(c, pid, base)
    return result


ASSETS = {"original.m4a", "guitar.m4a", "video.mp4", "cover.jpg"}


@app.get("/api/projects/{pid}/media/{name}")
def asset(pid: str, name: str):
    with store.db() as c:
        store.fetch(c, pid)
    folder = store.DATA / pid
    target = folder / name if name in ASSETS else separation.available(folder)[0].get(name)
    if target is None or not target.is_file():
        raise HTTPException(404, "媒体还未就绪")
    return FileResponse(target, media_type="audio/flac" if name.endswith(".flac") else None)


@app.get("/api/projects/{pid}/export/{fmt}")
def export(pid: str, fmt: str, rev: int | None = None):
    from .exporters import render

    types = {
        "gp5": "application/octet-stream",
        "mid": "audio/midi",
        "musicxml": "application/vnd.recordare.musicxml+xml",
        "txt": "text/plain",
        "json": "application/json",
        "pdf": "application/pdf",
    }
    if fmt not in types:
        raise HTTPException(404, "不支持此格式")
    with store.db() as c:
        p = store.fetch(c, pid)
        score = store.score_at(c, pid, rev or p["rev"])
    result, warnings = render(score, fmt)
    return Response(
        result,
        media_type=types[fmt],
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(score.title, safe='')}.{fmt}",
            "X-Export-Warnings": quote("；".join(warnings)[:490]),
            "Cache-Control": "no-store",
        },
    )


if (store.ROOT / "frontend/dist").is_dir():
    app.mount("/", StaticFiles(directory=store.ROOT / "frontend/dist", html=True), name="studio")
