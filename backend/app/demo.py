"""Original, deterministic plucked-string study used for smoke tests and the opt-in example."""

import io

import numpy as np
import soundfile as sf


def study(bars=16):
    sr = 22050
    pattern = [(48, 55, 60, 64), (43, 55, 59, 67), (41, 57, 60, 65), (45, 57, 60, 64)]
    order = [0, 1, 2, 1, 3, 1, 2, 1]
    rng = np.random.default_rng(2026)
    out = np.zeros(round(sr * bars * 2.5))
    for i in range(bars * 8):
        pitch = pattern[i // 8 % 4][order[i % 8]]
        freq = 440 * 2 ** ((pitch - 69) / 12)
        pos = round(sr * i * 0.3125)
        t = np.arange(min(len(out) - pos, round(sr * (1.86 if i % 8 == 0 else 0.59)))) / sr
        string = sum(
            np.sin(2 * np.pi * freq * n * t) * np.exp(-t * (1.9 + n * 0.69)) / n**1.45
            for n in range(1, 10)
        )
        attack = rng.normal(0, 0.09, len(t)) * np.exp(-t * 135)
        env = np.minimum(1, t * 640) * np.clip((t[-1] - t) * 35, 0, 1)
        out[pos : pos + len(t)] += (string + attack) * env * rng.uniform(0.76, 1)
    buf = io.BytesIO()
    sf.write(buf, out * 0.78 / max(abs(out)), sr, format="WAV")
    return buf.getvalue()
