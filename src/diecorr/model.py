"""Models, from "use last year's average" to gradient boosting with an uncertainty band."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURES, TARGET

CATEGORICAL = ["alloy", "toolmaker", "hollow"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]


def _encode(scale: bool) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
    ])


def candidates(seed: int = 0) -> dict:
    return {
        "average of past dies": make_pipeline(_encode(False), DummyRegressor()),
        "linear (ridge)": make_pipeline(_encode(True), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "gradient boosting": make_pipeline(
            _encode(False),
            HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=seed),
        ),
    }


@dataclass
class Prediction:
    correction_mm: float
    low_mm: float
    high_mm: float


class CorrectionModel:
    """Gradient boosting for the point estimate plus an 80 % band.

    The band comes from two quantile models (10th and 90th percentile). Fitted
    on a few hundred dies, those come out too narrow: they covered only about
    60 % of new dies. So the band is calibrated (conformalised quantile
    regression): the quantile models are fitted on 75 % of the history, and
    the band is widened until it covers 80 % of the other 25 %.
    """

    coverage = 0.8

    def __init__(self, seed: int = 0):
        self.seed = seed

        def gbm(**kw):
            return make_pipeline(_encode(False), HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=seed, **kw))

        alpha = (1 - self.coverage) / 2
        self.mid = gbm()
        self.low = gbm(loss="quantile", quantile=alpha)
        self.high = gbm(loss="quantile", quantile=1 - alpha)

    def fit(self, df: pd.DataFrame) -> CorrectionModel:
        self.mid.fit(df[FEATURES], df[TARGET])
        idx = np.random.default_rng(self.seed).permutation(len(df))
        fit, cal = df.iloc[idx[: int(0.75 * len(df))]], df.iloc[idx[int(0.75 * len(df)):]]
        self.low.fit(fit[FEATURES], fit[TARGET])
        self.high.fit(fit[FEATURES], fit[TARGET])

        # How far outside the raw band each calibration die falls (negative = inside).
        y = cal[TARGET].to_numpy()
        miss = np.maximum(self.low.predict(cal[FEATURES]) - y, y - self.high.predict(cal[FEATURES]))
        level = min(1.0, np.ceil((len(y) + 1) * self.coverage) / len(y))
        self.widen = float(np.quantile(miss, level))
        return self

    def predict(self, df: pd.DataFrame) -> list[Prediction]:
        x = df[FEATURES]
        mid = self.mid.predict(x)
        lo = self.low.predict(x) - self.widen
        hi = self.high.predict(x) + self.widen
        return [Prediction(m, min(l, m), max(h, m)) for m, l, h in zip(mid, lo, hi)]
