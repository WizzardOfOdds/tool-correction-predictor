"""How good are the predictions, and how many past dies do we need?

    python -m diecorr.evaluate           # comparison table
    python -m diecorr.evaluate --plot    # also docs/learning_curve.png
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from .data import FEATURES, TARGET, make_history
from .model import CorrectionModel, candidates

TOLERANCE_MM = 0.15   # a residual error below this is fixed in normal production


def compare(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """5-fold cross-validated errors. "within tolerance" is the share of dies where
    pre-correcting by the predicted amount would have left less than TOLERANCE_MM to fix."""
    cv = KFold(5, shuffle=True, random_state=seed)
    y = df[TARGET].to_numpy()
    rows = [{"model": "no pre-correction", "MAE (mm)": np.abs(y).mean(),
             "within tolerance": np.mean(np.abs(y) < TOLERANCE_MM)}]
    for name, model in candidates(seed).items():
        pred = cross_val_predict(model, df[FEATURES], y, cv=cv)
        err = np.abs(y - pred)
        rows.append({"model": name, "MAE (mm)": err.mean(), "within tolerance": np.mean(err < TOLERANCE_MM)})
    return pd.DataFrame(rows)


def learning_curve(sizes=(25, 50, 100, 200, 400, 800), repeats: int = 5) -> pd.DataFrame:
    """Error on a fixed set of 500 new dies, trained on histories of different length."""
    test = make_history(500, seed=999)
    rows = []
    for n in sizes:
        for r in range(repeats):
            train = make_history(n, seed=r)
            for name, model in candidates(r).items():
                if name == "average of past dies":
                    continue
                model.fit(train[FEATURES], train[TARGET])
                err = np.abs(test[TARGET] - model.predict(test[FEATURES]))
                rows.append({"dies": n, "model": name, "MAE (mm)": err.mean()})
    return pd.DataFrame(rows).groupby(["dies", "model"], as_index=False).mean()


def interval_coverage(df: pd.DataFrame, seed: int = 0) -> tuple[float, float]:
    """Share of 2,000 new dies whose true correction falls inside the 80 % band, and its mean width."""
    test = make_history(2000, seed=998)
    preds = CorrectionModel(seed).fit(df).predict(test)
    y = test[TARGET].to_numpy()
    inside = np.mean([p.low_mm <= t <= p.high_mm for p, t in zip(preds, y)])
    width = np.mean([p.high_mm - p.low_mm for p in preds])
    return float(inside), float(width)


def plot(curve: pd.DataFrame, path: str = "docs/learning_curve.png") -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, g in curve.groupby("model"):
        ax.plot(g["dies"], g["MAE (mm)"], marker="o", label=name)
    ax.axhline(TOLERANCE_MM, color="0.5", ls="--", lw=1)
    ax.text(curve["dies"].max(), TOLERANCE_MM, " tolerance", va="center", fontsize=9, color="0.4")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(sorted(curve["dies"].unique()), [str(x) for x in sorted(curve["dies"].unique())])
    ax.set_xlabel("past dies in the training data")
    ax.set_ylabel("mean abs. error (mm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    df = make_history()
    fmt = {"MAE (mm)": "{:.3f}".format, "within tolerance": "{:.0%}".format}
    print(compare(df).to_string(index=False, formatters=fmt))
    inside, width = interval_coverage(df)
    print(f"\n80 % band: covers {inside:.0%} of new dies, mean width {width:.2f} mm")
    curve = learning_curve()
    print("\n" + curve.pivot(index="dies", columns="model", values="MAE (mm)").round(3).to_string())
    if args.plot:
        plot(curve)


if __name__ == "__main__":
    main()
