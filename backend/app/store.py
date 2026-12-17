"""Single-machine queue and immutable score revisions; SQLite owns the active revision."""

import json
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import Field, model_validator

from .domain.score import STANDARD, Entity, Mode, Score, Track

ROOT = Path(__file__).resolve().parents[2]


# Only export storage settings to the worker. Qwen reads its own snapshot per request.
def _load_storage_settings():
    for key, value in dotenv_values(ROOT / ".env").items():
        if key.startswith("STRINGLAB_") and value is not None:
            os.environ.setdefault(key, value)


_load_storage_settings()
DATA = Path(os.getenv("STRINGLAB_DATA", ROOT / ".stringlab")).resolve()
MAX_MB = int(os.getenv("STRINGLAB_MAX_MB", "500"))
CACHE_LIMIT = int(float(os.getenv("STRINGLAB_CACHE_GB", "12")) * 2**30)
BUSY = ("queued", "running")


class Options(Entity):
    mode: Mode = "auto"
    tuning: list[int] = Field(default_factory=lambda: STANDARD.copy(), min_length=6, max_length=6)
    capo: int = Field(default=0, ge=0, le=12)
    bpm: float | None = Field(default=None, ge=30, le=300)
    meter: int = Field(default=4, ge=2, le=7)
    offset: float | None = Field(default=None, ge=0, le=60)
    separate: bool = False
    track: Track | None = None
    stems_only: bool = False
    string_model: bool = True
    polyphonic_model: bool = True
    auto_fretboard: bool = True
    video_offset: float | None = Field(default=None, ge=-7200, le=7200)
    corners: list[list[float]] = Field(default_factory=list, max_length=4)
    reference_fret: int = Field(default=0, ge=0, le=20)
    span: int = Field(default=12, ge=1, le=24)
    section: tuple[float, float] | None = None

    @model_validator(mode="after")
    def check(self):
        if not all(25 <= v <= 80 for v in self.tuning) or self.reference_fret + self.span > 24:
            raise ValueError("调弦或品位无效")
        if self.corners and (
            len(self.corners) != 4
            or any(len(pt) != 2 or not all(0 <= v <= 1 for v in pt) for pt in self.corners)
        ):
            raise ValueError("请在视频内标记指板四角")
        if self.stems_only and self.section:
            raise ValueError("分轨任务处理完整音频，请取消选段")
        if self.track is None:
            self.track = "guitar" if self.separate else "original"
        self.separate = self.stems_only or self.track != "original"
        if self.section and not 0 <= self.section[0] < self.section[1] <= 7200:
            raise ValueError("选段范围错误")
        return self


@contextmanager
def db(write=False):
    con = sqlite3.connect(DATA / "studio.sqlite3", timeout=10)
    con.row_factory = sqlite3.Row
    try:
        with con:
            if write:
                con.execute("BEGIN IMMEDIATE")
            yield con
    finally:
        con.close()


def setup():
    DATA.mkdir(exist_ok=True, parents=True, mode=0o700)
    with db() as c:
        c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS projects (
          id TEXT PRIMARY KEY, title TEXT NOT NULL, video INTEGER, paired INTEGER, created REAL, updated REAL,
          options TEXT NOT NULL, status TEXT DEFAULT 'queued', progress INTEGER DEFAULT 0,
          message TEXT DEFAULT '等待分析', rev INTEGER DEFAULT 0, pending INTEGER DEFAULT 0,
          playhead REAL DEFAULT 0, duration REAL DEFAULT 0, run INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS versions (
          id TEXT, rev INTEGER, source TEXT, created REAL, data TEXT, PRIMARY KEY(id,rev));
        """)


def fetch(c, pid):
    row = c.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not row:
        raise KeyError("项目不存在")
    p = dict(row)
    p["options"] = json.loads(p["options"])
    return p


def score_at(c, pid, rev):
    row = c.execute("SELECT data FROM versions WHERE id=? AND rev=?", (pid, rev)).fetchone()
    if not row:
        raise KeyError("谱面版本不存在")
    return Score.model_validate_json(row["data"])


def record(c, pid, score: Score, source: Literal["manual", "analysis", "restore"]):
    revision = c.execute("SELECT COALESCE(MAX(rev),0)+1 FROM versions WHERE id=?", (pid,)).fetchone()[0]
    c.execute(
        "INSERT INTO versions VALUES (?,?,?,?,?)",
        (pid, revision, source, time.time(), score.model_dump_json()),
    )
    return revision


def update(c, pid, **fields):
    fields["updated"] = time.time()
    names = ",".join(f"{k}=?" for k in fields)
    c.execute(f"UPDATE projects SET {names} WHERE id=?", (*fields.values(), pid))


def space(path: Path, needed: int = 0):
    if shutil.disk_usage(path).free < needed + 2 * 2**30:
        raise ValueError("磁盘剩余空间不足，请清理后重试（保留 2 GB 安全空间）")


def trim_cache():
    # These intermediates have no user edits, and are never served to a browser.
    entries = sorted(DATA.glob("*/cache/*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    total = 0
    for f in entries:
        total += f.stat().st_size
        if total > CACHE_LIMIT:
            f.unlink(missing_ok=True)
