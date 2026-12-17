"""Train an original-fingering ranker from paired recordings and per-string JAMS."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .app.pipeline import string_context, timbre, transcribe
from .app.services import phrase, phrase_ranker
from .benchmark import guitarset_truth
from .benchmark_qwen import matched_notes, windows
from .train_strings import TRAIN_PLAYERS, VALIDATION_PLAYER, recordings


def example(notes, boundary, neighbors, candidates, matched):
    """Comparison targets come only from observed, matched string/fret labels."""
    relevant = [i for i, n in enumerate(notes) if n.id in matched]
    x = np.stack(
        [phrase_ranker.features(notes, proposal, boundary, neighbors) for proposal in candidates]
    )
    y = np.array(
        [sum((p[i].string, p[i].fret) == matched[notes[i].id] for i in relevant) for p in candidates]
    )
    return x, y, len(relevant)


def examples(score, truth):
    matched = matched_notes(truth, score)
    for anchor, _ in windows(score, matched):
        _, _, notes, boundary, neighbors = phrase._window(score, anchor.id)
        proposals = [p for _, p in phrase._alternatives(score, notes, boundary, "original")]
        yield example(notes, boundary, neighbors, proposals, matched)


def dataset(root, electric):
    train, validation = [], []

    def add(target, wav, label):
        truth = guitarset_truth(label)
        score = transcribe.analyze(
            wav,
            wav,
            title="train",
            mode="auto",
            tuning=truth.tuning,
            capo=0,
            bpm=None,
            meter=4,
            offset=None,
            progress=lambda *_: None,
        )
        if any("模型" in warning for warning in score.warnings):
            raise ValueError("转录模型不可用")
        target.extend(examples(score, truth))

    for player, wav, label in recordings(root):
        if player in TRAIN_PLAYERS:
            add(train, wav, label)
        elif player == VALIDATION_PLAYER:
            add(validation, wav, label)
    for i in range(1, 5):
        (wav,) = electric.rglob(f"{i:02d}.wav")
        (label,) = electric.rglob(f"{i:02d}.jams")
        add(train, wav, label)
    return train, validation


def pairs(rows):
    differences = []
    weights = []
    for x, y, _ in rows:
        for i, j in combinations(range(len(y)), 2):
            gap = int(y[i] - y[j])
            if gap:
                differences.append(np.sign(gap) * (x[i] - x[j]))
                weights.append(abs(gap) / (len(y) - 1))
    if not differences:
        raise ValueError("没有可比较的已标注指法")
    return np.stack(differences), np.array(weights)


def fit(rows, penalty):
    x, w = pairs(rows)
    # Weight changes by their effect on note accuracy while limiting the
    # influence of phrases with many alternatives. Use training scales only.
    scale = np.sqrt(np.mean(x * x, axis=0)).clip(min=0.08)
    x = x / scale

    def objective(beta):
        z = x @ beta
        return w @ np.logaddexp(0, -z) + penalty * (beta @ beta) / 2, penalty * beta - x.T @ (
            w * expit(-z)
        )

    solution = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError("排序模型未收敛")
    return solution.x / scale


def metrics(rows, weights):
    return {
        "windows": len(rows),
        "matched": sum(k for _, _, k in rows),
        "first": sum(int(y[0]) for _, y, _ in rows),
        "ranked": sum(int(y[np.argmax(x @ weights)]) for x, y, _ in rows),
        "ceiling": sum(int(y.max()) for _, y, _ in rows),
    }


def train(train_rows, validation, dest):
    vx, vw = pairs(validation)

    def loss(weights):
        return float(vw @ np.logaddexp(0, -vx @ weights) / vw.sum())

    # Score the actual winning plans, not a probability calibration task.
    # On equal held-out accuracy favor the more regularized model.
    trials = [(penalty, fit(train_rows, penalty)) for penalty in (10, 100, 1000, 5000)]
    penalty, best = max(trials, key=lambda item: (metrics(validation, item[1])["ranked"], item[0]))
    result = {
        "version": 1,
        "features": list(phrase_ranker.FEATURES),
        "weights": best.tolist(),
        "training": metrics(train_rows, best),
        "validation": metrics(validation, best),
        "pair_count": len(pairs(train_rows)[0]),
        "penalty": penalty,
        "validation_loss": loss(best),
    }
    with dest.open("x") as handle:
        json.dump(result, handle, allow_nan=False, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guitarset", type=Path)
    parser.add_argument("electric", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not timbre.available() or string_context.load() is None:
        raise ValueError("请先安装单音及乐句辨弦模型")
    train(*dataset(args.guitarset, args.electric), args.output)
