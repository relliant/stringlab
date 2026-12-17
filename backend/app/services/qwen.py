"""The language model ranks existing choices. It never writes a score."""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
from dotenv import dotenv_values
from pydantic import Field, ValidationError

from ..domain.legato import endpoints
from ..domain.score import Entity, Score


class Request(Entity):
    note_id: str
    goal: Literal["original", "comfort", "easy"] = "comfort"


class Choice(Entity):
    position: str = Field(max_length=12)
    chord: str | None = Field(default=None, max_length=12)
    reason: str = Field(min_length=1, max_length=180)


class Unavailable(Exception):
    def __init__(self, message, status="unavailable"):
        super().__init__(message)
        self.status = status


ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


@dataclass(frozen=True)
class _Config:
    url: str
    model: str
    key: str = field(repr=False)

    @property
    def ready(self) -> bool:
        return bool(self.url and self.model and self.key)


def _config() -> _Config:
    # Keep credentials and endpoint consistent throughout the diagnostic requests.
    try:
        saved = dotenv_values(ENV_FILE)
    except (OSError, UnicodeError):
        saved = {}

    def value(name):
        return os.getenv(name, saved.get(name) or "").strip()

    return _Config(value("QWEN_BASE_URL"), value("QWEN_MODEL"), value("QWEN_API_KEY"))


def configured():
    return _config().ready


def call(path, body=None, *, config: _Config):
    if not config.ready:
        raise Unavailable("35B 未配置，使用本机指法计算", "not_configured")
    try:
        with httpx.Client(
            base_url=config.url.rstrip("/") + "/",
            headers={"Authorization": "Bearer " + config.key},
            trust_env=False,
            timeout=httpx.Timeout(30, connect=4),
        ) as client:
            res = client.get(path) if body is None else client.post(path, json=body)
            if res.status_code in (401, 403):
                raise Unavailable("35B 认证失败，请检查后端密钥", "auth_failed")
            if res.status_code in (400, 422) and body and "chat_template_kwargs" in body:
                raise Unavailable("35B 接口不支持快速模式", "unsupported_format")
            res.raise_for_status()
            return res.json()
    except httpx.TimeoutException as exc:
        raise Unavailable("35B 接口请求超时", "timeout") from exc
    except ValueError as exc:
        raise Unavailable("35B 接口返回格式错误", "invalid_response") from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise Unavailable("35B 接口未响应或服务异常", "service_error") from exc


class PhraseChoice(Entity):
    plan: str = Field(max_length=12)
    reason: str = Field(min_length=1, max_length=180)


def _chat(config, messages):
    body = {
        "model": config.model,
        "temperature": 0,
        "max_tokens": 144,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": messages,
    }
    try:
        return call("chat/completions", body, config=config)
    except Unavailable as exc:
        if exc.status != "unsupported_format":
            raise
        # A compatible server may only implement the standard chat fields.
        return call(
            "chat/completions",
            {"model": config.model, "temperature": 0, "max_tokens": 1024, "messages": messages},
            config=config,
        )


def _structured(payload, config, prompt, schema):
    raw = _chat(
        config,
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ],
    )
    try:
        content = raw["choices"][0]["message"]["content"].strip()
        return schema.model_validate_json(content.removeprefix("```json").removesuffix("```").strip())
    except (ValidationError, KeyError, IndexError, AttributeError, TypeError) as exc:
        raise Unavailable("35B 未给出有效的结构化建议", "invalid_response") from exc


def rank(payload, config: _Config | None = None):
    prompt = (
        "你是吉他指法校对员。按上下文和目标选一个弦品ID和一个和弦ID（无则 null）。tonePct 为一到六弦的音色概率百分比。"
        "original 结合音色和邻音把位，comfort 减少换把，easy 偏低品空弦。例如相邻音在五品附近，E4可用二弦五品。只输出 JSON，格式 "
        '{"position":"p0","chord":null,"reason":"一句中文理由"}。'
    )
    choice = _structured(payload, config or _config(), prompt, Choice)
    if choice.position not in payload["positions"] or (
        choice.chord is not None and choice.chord not in payload["chords"]
    ):
        raise Unavailable("35B 建议不在可用候选内")
    return choice


def rank_phrase(payload, config: _Config | None = None):
    prompt = (
        "仅选一个完整吉他指法ID。notes省略部分相同音，[拍,时值,MIDI,弦,品,固定]。plans按序列[弦,品]。"
        "tonePct是索引从0起的音符在1至6弦的音色概率%。evidence统计整句含延音的最大同时跨度span品、"
        "实际跨度reach千分弦长、超过3品换把次数jumps、最大换把maxJump品、同音换弦次数switch、"
        "最高品top、空弦数open、音色平均支持率tone、六至一弦指型shapes。"
        "original优先排除大跳和频繁换弦，再比较音色。高把位品距小，横按时宁可多跨一品也避免跳十品。"
        "comfort少换把小跨度，easy低品空弦。相当选p0。只输出JSON "
        '{"plan":"候选ID","reason":"15字内中文客观理由"}。'
    )
    choice = _structured(payload, config or _config(), prompt, PhraseChoice)
    if choice.plan not in payload["plans"]:
        raise Unavailable("35B 给出了未列出的乐句方案", "invalid_response")
    return choice


def advise(score: Score, req: Request):
    n = next((x for x in score.notes if x.id == req.note_id), None)
    if n is None:
        raise ValueError("音符不存在")
    if n.id in endpoints(score.notes):
        raise ValueError("该音已连接击勾弦，请先取消目标音技巧再单独调整弦品")
    if n.technique == "dead":
        raise ValueError("X 闷音没有固定音高，请直接选择琴弦")
    around = [
        a
        for a in score.notes
        if a.technique != "dead" and a.id != n.id and abs(a.beat - n.beat) <= score.meter * 2
    ]
    taken = {
        a.string
        for a in score.notes
        if a.id != n.id and a.beat < n.beat + n.length - 0.001 and n.beat < a.beat + a.length - 0.001
    }
    options = [p for p in score.positions(n.pitch) if p.string not in taken]
    if not options:
        raise ValueError("没有空闲琴弦，请先调整延音或调弦")
    nearby = sorted(around, key=lambda a: abs(a.beat - n.beat))[:6]

    def cost(pos):
        distance = sum(abs(pos.fret - a.fret) for a in nearby if a.fret) if pos.fret else 0
        return (
            0 if req.goal == "original" and pos.string == n.string else 1,
            distance + pos.fret * (3 if req.goal == "easy" else 0.35),
        )

    options.sort(key=cost)
    positions = {f"p{i}": p.model_dump() for i, p in enumerate(options)}
    chords = {}
    ch = max((c for c in score.chords if c.beat <= n.beat), key=lambda c: c.beat, default=None)
    if ch and not ch.locked and re.fullmatch("[A-G][#b]?m?(7|maj7)?", ch.name):
        chords["c0"] = ch.name
        # Only add triads supported by actual notes in this bar.
        pcs = {
            a.pitch % 12
            for a in [n, *around]
            if int(a.beat // score.meter) == int(n.beat // score.meter)
        }
        for i, root in enumerate(["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]):
            for third, suffix in ((4, ""), (3, "m")):
                if {i, (i + third) % 12, (i + 7) % 12} <= pcs and root + suffix not in chords.values():
                    chords[f"c{len(chords)}"] = root + suffix
    payload = {
        "goal": req.goal,
        "pitch": n.pitch,
        "beat": n.beat,
        "current": [n.string, n.fret],
        "tonePct": [round(100 * p) for p in n.string_scores] if n.string_scores else None,
        "tuning": score.tuning,
        "capo": score.capo,
        "positions": positions,
        "chords": chords,
        "context": [
            [round(a.beat, 3), a.pitch, a.string, a.fret]
            for a in sorted(around, key=lambda a: abs(a.beat - n.beat))[:48]
        ],
    }
    result = {
        "options": list(positions.values()),
        "source": "local",
        "chord": None,
        "message": "",
        "position": positions["p0"],
        "reason": "按邻近音的换把距离和品位排序，已排除同时发声的占用弦。",
    }
    try:
        choice = rank(payload)
        position = positions[choice.position]
        reason = choice.reason
        # Avoid repeating model-generated pitch names, fret numbers or
        # percentages that can disagree with the selected legal position.
        if re.search(r"[A-Za-z0-9%％]|[零一二三四五六七八九十]+\s*[弦品]|空弦", reason):
            string, fret = position["string"], position["fret"]
            action = f" {fret} 品" if fret else "空弦"
            reason = f"本机核对为 {string} 弦{action}，与同时发声的音符没有占弦冲突。"
            if n.string_scores:
                reason += f"该弦的音色支持率为 {n.string_scores[string - 1]:.0%}。"
        result.update(
            source="qwen",
            position=position,
            reason=reason,
            chord=chords.get(choice.chord),
        )
    except Unavailable as e:
        result["message"] = str(e)
    return result


def diagnose():
    config = _config()
    checks = {"configured": config.ready, "model": False, "chat": False, "json": False, "phrase": False}
    if not config.ready:
        return checks
    try:
        models = call("models", config=config)
        checks["model"] = any(m.get("id") == config.model for m in models["data"])
        reply = _chat(config, [{"role": "user", "content": "只回答 OK"}])
        checks["chat"] = bool(reply["choices"][0]["message"]["content"])
        rank(
            {"pitch": 64, "positions": {"p0": {"string": 1, "fret": 0}}, "chords": {}, "goal": "easy"},
            config,
        )
        checks["json"] = True
        rank_phrase(
            {
                "goal": "easy",
                "meter": 4,
                "tuning": [64, 59, 55, 50, 45, 40],
                "capo": 0,
                "notes": [[0, 1, 64, 2, 5, 0], [1, 1, 65, 1, 1, 0]],
                "neighbors": [],
                "chords": [],
                "plans": {"p0": [[1, 0], [1, 1]], "p1": [[2, 5], [2, 6]]},
            },
            config,
        )
        checks["phrase"] = True
    except Unavailable as exc:
        checks["error"] = {
            "auth_failed": "认证失败，请检查后端密钥",
            "timeout": "接口请求超时，请检查服务连接",
            "invalid_response": "接口返回无效数据，请检查模型和服务",
            "service_error": "接口连接或服务异常，请检查服务配置",
        }.get(exc.status, "接口验证失败，请检查服务配置")
        checks["error_status"] = exc.status
    except (KeyError, TypeError, IndexError, AttributeError):
        checks["error"] = "接口返回无效数据，请检查模型和服务"
        checks["error_status"] = "invalid_response"
    return checks
