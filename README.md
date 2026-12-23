# tool-correction-predictor

**AI die correction for aluminium extrusion:** a machine-learning model
suggests how to correct a die before its first trial.

*Built with the help of Claude Code.*

Every new aluminium extrusion die gets a trial run, and the first trial is
almost never right. Thin walls run faster than thick ones, the profile comes
out bent or wavy, and a toolmaker corrects the die by hand, lengthening or
shortening the bearing surfaces. Then the die is tried again. Each loop costs
press time, material and days.

The idea comes from an internship in aluminium tooling in 2025. The corrections
aren't random: they depend on the alloy, the wall thicknesses and the shape.
Toolmakers carry that knowledge in their heads. If a shop has logged past
dies together with the corrections they needed, a model can suggest a
pre-correction before the first trial.

This repo is a toy version of that, on synthetic data.

## The machine learning

This is supervised machine learning on tabular data, built with
scikit-learn. No language model is involved.

- **Input:** alloy, wall thicknesses, profile size and shape, hollow or
  solid, process settings and the toolmaker.
- **Output:** the correction the die will probably need, in mm, with a range.
- **Models compared:** the average of past dies as a baseline, ridge
  regression and gradient boosting (`HistGradientBoostingRegressor`), each
  scored by cross-validation.
- **Uncertainty:** two quantile models give the range, calibrated on
  held-out dies (conformalised quantile regression).

The training data is synthetic, so the results show how the method behaves,
not how accurate it would be on a real press.

## Results

400 past dies, 5-fold cross-validation. "Within tolerance" is the share of
dies where pre-correcting by the predicted amount would have left less than
0.15 mm to fix, i.e. the die would likely have passed its first trial.

| model | mean abs. error | within tolerance |
|---|---:|---:|
| no pre-correction (today) | 0.93 mm | 2 % |
| average of past dies | 0.50 mm | 17 % |
| linear model (ridge) | 0.20 mm | 52 % |
| gradient boosting | 0.15 mm | 64 % |

**How much history do you need?** This is the practical question for a
real shop, since most don't log corrections in a usable form yet.

![learning curve](docs/learning_curve.png)

Below about 100 dies, the linear model is the better choice. Gradient
boosting needs data to learn the interactions (a hollow die in a hard alloy
with very uneven walls), but once it has a few hundred examples, it keeps
improving while the linear model stops. So in practice: start logging, use
the linear model from the first few dozen dies, and switch later.

**Knowing when not to trust it.** A prediction comes with an 80 % band from
two quantile models. Out of the box, those bands were too narrow: they
contained the true correction only about 60 % of the time. They are now
calibrated on held-out dies (conformalised quantile regression) and cover
88 % of new dies. The average band is 0.64 mm wide. That is too wide to skip
the trial, but good enough to flag which dies will probably need a second
loop.

## Usage

```
pip install -e .[dev]
python -m diecorr.evaluate --plot         # tables above + learning curve
python -m diecorr.predict --alloy 6082 --wall-min 1.8 --wall-ratio 2.5 \
    --circle 160 --shape-factor 5.5 --hollow --toolmaker B
expected correction: 1.80 mm (80 % band 1.18 to 2.14 mm, from 400 past dies)
pytest
```

`data/history.csv` is the synthetic history, one row per die. A real shop
export in the same columns would drop straight in with `--history`.

## The data

`src/diecorr/data.py` generates it from a formula that follows shop-floor
rules of thumb:

- harder alloys (7020 > 6082 > 6063 > 6060) need bigger corrections
- the more uneven the wall thicknesses, the bigger the flow imbalance
- complex shapes, thin walls, large profiles and hollow dies make it worse
- a hotter billet flows more evenly, a faster ram less so
- each toolmaker has a small personal bias

plus measurement noise. The directions are right, but the magnitudes are
invented, and the formula is simpler than any real die. The point of the
repo is the workflow: which model for how much data, how to measure whether
a prediction is useful, and how to make its uncertainty honest. It does not
claim these particular numbers.

## What a real version would need

- A log of past dies: profile drawing features (from CAD), alloy, press and
  process settings, and every correction the toolmaker made, per trial.
  Collecting this data is the hard part, not the model.
- Corrections are really a map over the die opening, not one number. A real
  model would predict per section of the profile.
- The toolmakers in the loop. The model proposes, they decide.
