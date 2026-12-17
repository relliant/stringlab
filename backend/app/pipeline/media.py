"""Decode only local media containers, never playlists or remote URLs."""

import json
import math
import subprocess
from pathlib import Path

from ..store import space

FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,wav,mp3,flac,ogg,matroska,webm,aac,aiff"
INPUT = ["-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-threads", "3", "-i"]


def probe(path: Path):
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            *INPUT,
            str(path),
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,duration:stream_disposition=attached_pic",
            "-of",
            "json",
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode:
        raise ValueError("无法解析媒体，请检查文件或转换为常用音视频格式")
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    audio = any(s["codec_type"] == "audio" for s in streams)
    duration = float(info.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or duration < 0.25 or duration > 7200:
        raise ValueError("只支持 0.25 秒到 2 小时的素材")
    if video and video["width"] * video["height"] > 4096 * 2304:
        raise ValueError("请先将视频缩小至 4K 以内")
    return duration, video, audio


def convert(path, dest, *args):
    tmp = dest.with_name("building-" + dest.name)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-y",
            *INPUT,
            str(path),
            "-map_metadata",
            "-1",
            "-t",
            "7200",
            *args,
            "-threads",
            "3",
            str(tmp),
        ],
        capture_output=True,
        check=False,
        timeout=3600,
    )
    if proc.returncode:
        raise ValueError("媒体解码失败，请检查音视频轨是否完整")
    tmp.replace(dest)


def unpack(folder: Path, paired: bool):
    path = folder / "source"
    main = folder / "paired" if paired else path
    duration, video, audio = probe(path)
    if paired:
        duration = probe(main)[0]
    space(folder, int(duration * 1_500_000))
    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    wav = cache / "main.wav"
    if not wav.exists():
        convert(main, wav, "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le")
    if not (folder / "original.m4a").exists():
        convert(wav, folder / "original.m4a", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart")
    side = cache / "camera.wav"
    if video:
        if not (folder / "video.mp4").exists():
            convert(
                path,
                folder / "video.mp4",
                "-map",
                "0:V:0",
                "-an",
                "-vf",
                "scale='min(1280,iw)':-2:force_divisible_by=2:force_original_aspect_ratio=decrease",
                "-c:v",
                "libx264",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-movflags",
                "+faststart",
            )
        if not (folder / "cover.jpg").exists():
            convert(folder / "video.mp4", folder / "cover.jpg", "-frames:v", "1", "-vf", "scale=520:-2")
        if paired and audio and not side.exists():
            convert(path, side, "-vn", "-ac", "1", "-ar", "22050")
    return wav, side if side.exists() else None
