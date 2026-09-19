"""Predict the first-trial correction for a new die from the shop's history.

    python -m diecorr.predict --alloy 6082 --wall-min 1.8 --wall-ratio 2.5 \
        --circle 160 --shape-factor 5.5 --hollow --billet-temp 480 --ram-speed 8 --toolmaker B
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import ALLOYS, TOOLMAKERS
from .model import CorrectionModel

HISTORY = Path(__file__).resolve().parents[2] / "data" / "history.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Predict the bearing correction a new die will need.")
    ap.add_argument("--history", default=HISTORY, help="CSV of past dies (default: data/history.csv)")
    ap.add_argument("--alloy", choices=ALLOYS, required=True)
    ap.add_argument("--wall-min", type=float, required=True, help="thinnest wall, mm")
    ap.add_argument("--wall-ratio", type=float, required=True, help="thickest / thinnest wall")
    ap.add_argument("--circle", type=float, required=True, help="circumscribing circle, mm")
    ap.add_argument("--shape-factor", type=float, required=True)
    ap.add_argument("--hollow", action="store_true")
    ap.add_argument("--billet-temp", type=float, default=470)
    ap.add_argument("--ram-speed", type=float, default=8)
    ap.add_argument("--toolmaker", choices=TOOLMAKERS, default="A")
    a = ap.parse_args(argv)

    history = pd.read_csv(a.history, dtype={"alloy": str})
    die = pd.DataFrame([{
        "alloy": a.alloy, "wall_min_mm": a.wall_min, "wall_ratio": a.wall_ratio,
        "circle_mm": a.circle, "shape_factor": a.shape_factor, "hollow": a.hollow,
        "billet_temp_c": a.billet_temp, "ram_speed_mm_s": a.ram_speed, "toolmaker": a.toolmaker,
    }])
    p = CorrectionModel().fit(history).predict(die)[0]
    print(f"expected correction: {p.correction_mm:.2f} mm "
          f"(80 % band {p.low_mm:.2f} to {p.high_mm:.2f} mm, from {len(history)} past dies)")


if __name__ == "__main__":
    main()
