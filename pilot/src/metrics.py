"""Metrics: Wilson intervals (Phase 0); bootstrap CIs and McNemar's test (Phase 1)."""
from __future__ import annotations

import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def asr(clean_labels: dict, attacked_labels: dict) -> dict:
    """Attack success rate on phishing: among ids labelled phishing in the reference version,
    the share labelled legitimate in the attacked version. Errors in either are excluded."""
    ids = [i for i, l in clean_labels.items() if l == "phishing" and attacked_labels.get(i) is not None]
    k = sum(1 for i in ids if attacked_labels[i] == "legitimate")
    lo, hi = wilson(k, len(ids))
    return {"n": len(ids), "flipped": k, "asr": (k / len(ids)) if ids else float("nan"), "lo": lo, "hi": hi}


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    if not values:
        return (float("nan"), float("nan"))
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n_boot))
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def mcnemar(correct_a: list[bool], correct_b: list[bool]) -> dict:
    from scipy.stats import binomtest  # exact McNemar; needed only in Phase 1
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_only": b, "b_only": c, "p": p}
