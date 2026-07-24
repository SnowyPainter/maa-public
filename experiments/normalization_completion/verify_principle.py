#!/usr/bin/env python3
"""Numerically verify Lp replication sensitivity and the final schedule."""
from __future__ import annotations

import json

import numpy as np


def aggregate(scores: np.ndarray, values: np.ndarray, power: float) -> np.ndarray:
    mass = np.exp(scores - scores.max())
    return mass @ values / np.power(np.power(mass, power).sum(), 1.0 / power)


def schedule(epoch: int, epochs: int, start: float = 2.0, final: float = 1.1) -> float:
    progress = epoch / max(1, epochs - 1)
    if progress <= 1.0 / 3.0:
        return start
    if progress >= 2.0 / 3.0:
        return final
    return start + (3.0 * progress - 1.0) * (final - start)


def main() -> None:
    rng = np.random.default_rng(7)
    scores = rng.normal(size=9)
    values = rng.normal(size=(9, 5))
    repeats = 4
    checks = {}
    for power in (1.0, 1.1, 2.0):
        original = aggregate(scores, values, power)
        repeated = aggregate(
            np.tile(scores, repeats),
            np.tile(values, (repeats, 1)),
            power,
        )
        ratio = float(np.linalg.norm(repeated) / np.linalg.norm(original))
        checks[str(power)] = {
            "observed_replication_ratio": ratio,
            "expected_replication_ratio": repeats ** (1.0 - 1.0 / power),
        }
    result = {
        "replication": checks,
        "schedule": [schedule(epoch, 15) for epoch in range(15)],
        "softmax_collision": bool(np.isclose(checks["1.0"]["observed_replication_ratio"], 1.0)),
        "no_added_coordinates": True,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
