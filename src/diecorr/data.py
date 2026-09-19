"""Synthetic history of aluminium extrusion dies and their first-trial corrections.

When a new die is made, it goes onto the press for a trial. The profile
usually comes out uneven: thin walls run fast and thick ones slow, so the
profile bends or waves. The toolmaker then corrects the die by hand,
lengthening or shortening the *bearing* (the land that slows the metal down)
at the fast spots. The target here is the largest bearing correction, in mm,
that the first trial needed.

The generating formula is invented, but it follows the shop-floor intuition.
Corrections grow with alloy stiffness, with how uneven the wall thicknesses
are, with profile complexity and with hollow dies. They shrink at higher
billet temperature. Each toolmaker also has a slight habit of their own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Relative flow stress at extrusion temperature (6060 = 1).
ALLOYS = {"6060": 1.00, "6063": 1.05, "6082": 1.35, "7020": 1.65}
TOOLMAKERS = {"A": 0.00, "B": 0.08, "C": -0.05}

FEATURES = ["alloy", "wall_min_mm", "wall_ratio", "circle_mm", "shape_factor",
            "hollow", "billet_temp_c", "ram_speed_mm_s", "toolmaker"]
TARGET = "correction_mm"


def make_history(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "alloy": rng.choice(list(ALLOYS), n, p=[0.35, 0.3, 0.25, 0.1]),
        "wall_min_mm": rng.uniform(1.2, 4.0, n).round(1),
        "wall_ratio": rng.uniform(1.0, 4.0, n).round(2),       # thickest / thinnest wall
        "circle_mm": rng.uniform(40, 250, n).round(0),         # circumscribing circle
        "shape_factor": rng.uniform(1.0, 8.0, n).round(1),     # perimeter per area, normalised
        "hollow": rng.random(n) < 0.4,
        "billet_temp_c": rng.uniform(440, 500, n).round(0),
        "ram_speed_mm_s": rng.uniform(3, 15, n).round(1),
        "toolmaker": rng.choice(list(TOOLMAKERS), n),
    })
    df[TARGET] = true_correction(df) + rng.normal(0, 0.08, n)
    return df


def true_correction(df: pd.DataFrame) -> np.ndarray:
    flow = df["alloy"].map(ALLOYS).to_numpy()
    imbalance = np.log(df["wall_ratio"].to_numpy())            # 0 for a uniform wall
    complexity = (df["shape_factor"].to_numpy() / 4) ** 1.3
    thin = 1.5 / df["wall_min_mm"].to_numpy()
    size = df["circle_mm"].to_numpy() / 150
    hot = (df["billet_temp_c"].to_numpy() - 470) / 30
    speed = df["ram_speed_mm_s"].to_numpy() / 10

    c = 0.35 * flow * imbalance * complexity * (1 + 0.5 * thin)
    c += 0.15 * size * flow
    c *= np.where(df["hollow"], 1.4, 1.0)
    c *= 1 - 0.25 * hot + 0.15 * speed
    c += df["toolmaker"].map(TOOLMAKERS).to_numpy()
    return c
