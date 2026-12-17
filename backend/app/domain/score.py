"""Shared score contract. String 1 is high E; fret 0 is relative to the capo."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

STANDARD = [64, 59, 55, 50, 45, 40]
Mode = Literal["auto", "mix", "fingerstyle", "chords", "solo"]
Track = Literal["original", "guitar", "lead", "overdub"]


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Position(Entity):
    string: int = Field(ge=1, le=6)
    fret: int = Field(ge=0, le=24)


class Note(Entity):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    pitch: int = Field(ge=0, le=127)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    beat: float = Field(ge=0)
    length: float = Field(gt=0)
    velocity: int = Field(default=85, ge=1, le=127)
    string: int | None = Field(default=None, ge=1, le=6)
    fret: int | None = Field(default=None, ge=0, le=24)
    confidence: float = Field(default=0.5, ge=0, le=1)
    source: Literal["audio", "vision", "manual"] = "audio"
    # Optional evidence for strings 1..6. Separate from pitch confidence.
    string_scores: list[Annotated[float, Field(ge=0, le=1)]] | None = Field(
        default=None, min_length=6, max_length=6
    )
    visual_evidence: Literal["tip", "hand", "context", "phrase", "range"] | None = None
    candidates: list[Position] = Field(default_factory=list, max_length=6)
    technique: Literal["slide", "bend", "hammer", "pull", "vibrato", "dead", "palm_mute"] | None = None
    legato_from: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    technique_confidence: float | None = Field(default=None, ge=0, le=1)
    technique_source: Literal["tab", "mute_model"] | None = None
    slide_to: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    bend_semitones: float | None = Field(default=None, ge=0.5, le=4, multiple_of=0.5)
    locked: bool = False

    @model_validator(mode="after")
    def check(self):
        if self.bend_semitones is not None and self.technique != "bend":
            raise ValueError("只有推弦可以指定幅度")
        if self.technique_source and (
            not self.technique or (self.technique_source == "mute_model" and self.technique != "dead")
        ):
            raise ValueError("技巧与识别来源不符")
        if self.slide_to is not None and (self.technique != "slide" or self.slide_to == self.id):
            raise ValueError("滑音目标须为另一个音符")
        if self.legato_from is not None and self.technique not in ("hammer", "pull"):
            raise ValueError("只有击弦和勾弦可以指定来源音")
        if self.end <= self.start or (self.string is None) != (self.fret is None):
            raise ValueError("音符时长或弦品无效")
        if self.technique == "dead" and (self.string is None or self.fret != 0):
            raise ValueError("闷音必须指定弦，且品位为 0")
        if self.string_scores is not None and abs(sum(self.string_scores) - 1) > 0.0001:
            raise ValueError("各弦音色分数之和必须为 1")
        if self.visual_evidence and (self.source != "vision" or not self.fret):
            raise ValueError("视频证据需要对应的按弦位置")
        return self


class Chord(Entity):
    beat: float = Field(ge=0)
    name: str = Field(max_length=24, min_length=1)
    confidence: float = Field(default=0.5, ge=0, le=1)
    locked: bool = False


class Score(Entity):
    version: Literal[1] = 1
    # Null denotes a legacy version whose input track was not recorded.
    track: Track | Literal["mixed"] | None = None
    title: str = Field(default="未命名", max_length=128)
    duration: float = Field(gt=0, le=7200)
    bpm: float = Field(default=96, ge=30, le=300)
    meter: int = Field(default=4, ge=2, le=7)  # quarter notes per bar
    # Seconds of quarter-note boundaries, beginning with bar one, beat one.
    beats: list[float] = Field(default_factory=list, max_length=40000)
    tuning: list[int] = Field(default_factory=lambda: STANDARD.copy(), min_length=6, max_length=6)
    capo: int = Field(default=0, ge=0, le=12)
    notes: list[Note] = Field(default_factory=list, max_length=60000)
    chords: list[Chord] = Field(default_factory=list, max_length=40000)
    video_offset: float = Field(default=0, ge=-7200, le=7200)  # video time minus audio time
    warnings: list[str] = Field(default_factory=list, max_length=100)

    def positions(self, pitch: int) -> list[Position]:
        return [
            Position(string=i + 1, fret=pitch - p - self.capo)
            for i, p in enumerate(self.tuning)
            if self.capo <= pitch - p <= 24
        ]

    @model_validator(mode="after")
    def check(self):
        if any(p < 25 or p > 80 for p in self.tuning):
            raise ValueError("调弦超出范围")
        if any(a >= b for a, b in zip(self.beats, self.beats[1:])) or any(
            abs(t) > self.duration + 20 for t in self.beats
        ):
            raise ValueError("节拍时间必须递增")
        ids = set()
        for n in self.notes:
            if n.id in ids or n.end > self.duration + 0.1 or n.beat + n.length > self.duration * 5 + 16:
                raise ValueError("音符重复或超出曲长")
            ids.add(n.id)
            if n.string and (
                self.tuning[n.string - 1] + self.capo + n.fret != n.pitch or n.fret + self.capo > 24
            ):
                raise ValueError("弦品与音高不一致")
        if any(n.slide_to for n in self.notes):
            from .legato import slides

            valid = slides(self.notes)
            if any(n.slide_to and n.id not in valid for n in self.notes):
                raise ValueError("滑音须连接同弦紧邻、品位不同且时值相接的两个实音")
        if any(c.beat > self.duration * 5 + 16 for c in self.chords):
            raise ValueError("和弦超出曲长")
        return self
