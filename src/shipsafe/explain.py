"""Why one delivery got its percentage: exact Shapley (SHAP) values, in probability points.

``average + sum(effects) == prediction``. A reason's effect is how much the prediction moves when
its real value replaces the values of typical deliveries, averaged over every order in which the
reasons can be added. With five reasons there are only 32 combinations, so no sampling is needed.

The values explain the model. They do not prove what causes a delay.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

# Inputs a person sees as one reason are moved together.
REASONS: dict[str, list[str]] = {
    "hour": ["hour"],
    "distance_km": ["distance_km"],
    "parcel_weight_kg": ["parcel_weight_kg"],
    "raining": ["raining"],
    "driver": ["driver_late_rate", "driver_deliveries"],
}


def shapley_values(
    estimator,
    row: pd.DataFrame,
    background: pd.DataFrame,
    reasons: dict[str, list[str]] = REASONS,
) -> tuple[float, dict[str, float]]:
    """(average prediction on ``background``, effect of each reason) for the one-row ``row``."""
    names = list(reasons)
    n = len(names)
    subsets = [frozenset(c) for size in range(n + 1) for c in combinations(names, size)]
    frames = []
    for known in subsets:
        frame = background.copy()
        for name in known:
            for column in reasons[name]:
                frame[column] = row[column].iloc[0]
        frames.append(frame)
    p = estimator.predict_proba(pd.concat(frames, ignore_index=True))[:, 1]
    value = dict(zip(subsets, p.reshape(len(subsets), -1).mean(axis=1), strict=True))

    effects = {}
    for name in names:
        effects[name] = float(
            np.sum(
                [
                    factorial(len(s))
                    * factorial(n - len(s) - 1)
                    / factorial(n)
                    * (value[s | {name}] - value[s])
                    for s in subsets
                    if name not in s
                ]
            )
        )
    return float(value[frozenset()]), effects
