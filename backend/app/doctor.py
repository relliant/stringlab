"""Run with python -m backend.app.doctor. Never print credentials or request bodies."""

import json
import shutil

from . import store
from .pipeline import attacks, overdrive, polyphonic, string_context, timbre
from .pipeline.separation import NAME, SHA, layer_available, mono_available, tracking_available
from .services import phrase_ranker
from .services.qwen import diagnose


def main():
    import hashlib

    import onnxruntime as ort
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from mediapipe import solutions

    store.setup()
    weights = store.DATA / "weights" / NAME
    checks = {
        "layer_model": layer_available(),
        "mono_model": mono_available(),
        "tracking_model": tracking_available(),
        "phrase_ranker": phrase_ranker.load() is not None,
        "attack_model": attacks.load() is not None,
        "polyphonic_model": polyphonic.load() is not None,
        "string_model": timbre.available(),
        "string_context_model": string_context.load() is not None,
        "drive_model": overdrive.load() is not None,
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffprobe": bool(shutil.which("ffprobe")),
        "free_gb": round(shutil.disk_usage(store.DATA).free / 2**30, 1),
        "basic_pitch": bool(
            ort.InferenceSession(
                str(ICASSP_2022_MODEL_PATH), providers=["CPUExecutionProvider"]
            ).get_inputs()
        ),
        "six_stem_weights": weights.exists()
        and hashlib.sha256(weights.read_bytes()).hexdigest() == SHA,
    }
    with solutions.hands.Hands(static_image_mode=True) as hands:
        checks["hands"] = bool(hands)
    try:
        import torch
        from demucs import apply

        checks["demucs"] = bool(apply.apply_model)
        checks["cuda"] = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() and torch.ones(1, device="cuda").item() == 1
            else False
        )
    except ImportError:
        checks.update(demucs=False, cuda=False)
    checks["qwen"] = diagnose()
    print(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
