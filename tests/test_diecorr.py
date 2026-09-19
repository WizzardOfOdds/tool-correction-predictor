import numpy as np
import pandas as pd

from diecorr.data import FEATURES, TARGET, make_history, true_correction
from diecorr.model import CorrectionModel
from diecorr.predict import main


def test_history_is_reproducible_and_complete():
    a, b = make_history(50, seed=3), make_history(50, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == FEATURES + [TARGET]
    assert not a.isna().any().any()


def test_physics_direction():
    base = make_history(1, seed=0).assign(alloy="6060", hollow=False, toolmaker="A")
    harder = base.assign(alloy="7020")
    uneven = base.assign(wall_ratio=base["wall_ratio"] + 1)
    hotter = base.assign(billet_temp_c=base["billet_temp_c"] + 20)
    c = true_correction(base)[0]
    assert true_correction(harder)[0] > c
    assert true_correction(uneven)[0] > c
    assert true_correction(hotter)[0] < c


def test_model_beats_the_average():
    train, test = make_history(400, seed=0), make_history(300, seed=1)
    preds = CorrectionModel().fit(train).predict(test)
    mae = np.mean([abs(p.correction_mm - y) for p, y in zip(preds, test[TARGET])])
    assert mae < 0.5 * np.mean(np.abs(test[TARGET] - train[TARGET].mean()))


def test_band_covers_at_least_the_promised_share():
    train, test = make_history(400, seed=0), make_history(1000, seed=2)
    preds = CorrectionModel().fit(train).predict(test)
    inside = np.mean([p.low_mm <= y <= p.high_mm for p, y in zip(preds, test[TARGET])])
    assert inside >= 0.75            # 80 % target, small allowance for sampling noise
    assert all(p.low_mm <= p.correction_mm <= p.high_mm for p in preds)


def test_cli(capsys):
    main(["--alloy", "6063", "--wall-min", "2", "--wall-ratio", "1.5", "--circle", "90",
          "--shape-factor", "3"])
    assert "expected correction" in capsys.readouterr().out
