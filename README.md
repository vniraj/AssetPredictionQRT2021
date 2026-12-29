# qrt2021

Predicting the direction of 100 liquid assets from the same-day returns of 100
illiquid ones. This is a solution to the
[QRT 2021 data challenge](https://challengedata.ens.fr/challenges/44), packaged as
a small Python library with a command-line tool.

The model scores **0.753** in cross-validation on the challenge metric, accuracy
weighted by the size of the true return. Always guessing at random scores 0.5.

## How it works

The training file has 267,100 rows but only 2,748 distinct days, so the sample is
small and noisy. Each step below adds structure or shrinkage to cope with that.

1. **Scale by asset and by day**, so that volatile days do not dominate the fit.
2. **Fit an elastic net per liquid asset** on the illiquid returns and their sector
   averages. One penalty strength is shared by all targets.
3. **Correct for the period.** Links between assets drift over time, and the days are
   shuffled and undated. However, assets go missing in temporary, overlapping blocks,
   so *which* assets are missing hints at when a day happened. A random walk over days
   with shared gaps gives a similarity between days. A local ridge regression on the
   elastic net's errors then gives most weight to the most similar days.
4. **Link the targets** by pulling predictions towards the main common movements of the
   liquid assets.

## Results

Each row adds one step to the row above it.

| Model | CV score | Public score |
|---|---|---|
| Best number of correlates per target | 0.7384 | 0.7390 |
| Elastic net | 0.7443 | |
| + sector averages | 0.7452 | 0.7461 |
| + day scaling and linked targets | 0.7464 | |
| + similar days, by directly shared gaps | 0.7513 | 0.7510 |
| + chains between similar days (this library) | 0.7529 | not submitted |

- CV is 5-fold and split by day. All scalings that involve the targets use the fitting
  days only.
- From the elastic net onwards, the score is the best of a few penalty strengths on the
  same folds, and other settings were tuned on the same days. Expect it to be slightly
  optimistic.
- Rows above the last come from earlier versions of the code that are not included here.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/vniraj/AssetPredictionQRT2021.git
cd AssetPredictionQRT2021
pip install -e .
```

The challenge data is not included. Download it from the challenge page (free account
needed) and place it in `data/` as described in [data/README.md](data/README.md).

## Usage

### Command line

```bash
qrt2021 cv                                 # score each penalty strength
qrt2021 cv --baseline                      # also score a simple baseline
qrt2021 predict --output submission.csv    # choose the penalty, refit, predict
qrt2021 predict --alphas 0.12              # skip the search
```

Use `--data PATH` if the files are somewhere else, and `--help` for all options.

### Python

```python
from qrt2021 import ModelConfig, PeriodAwareElasticNet, load_dataset
from qrt2021 import cross_val_predict, weighted_accuracy
from qrt2021.similarity import dataset_similarity

data = load_dataset("data")
S_train, S_test = dataset_similarity(data)

config = ModelConfig(alpha=0.12)
pred = cross_val_predict(data, S_train, config)
print(weighted_accuracy(data.R_train, pred))

model = PeriodAwareElasticNet(data.group_weights, config)
model.fit(data.F_train, data.R_train)
data.submission(model.predict(data.F_test, S_test)).to_csv("submission.csv")
```

To switch a step off, change its setting: `ModelConfig(shared_weight=0)` predicts each
target separately, and `SimilarityConfig(chain=0)` uses direct links between days only.

## Project structure

```
src/qrt2021/
├── data.py          load the files, reshape to days x assets, write submissions
├── similarity.py    which days come from the same period
├── model.py         the main model and its settings
├── validation.py    cross-validation by day, choice of penalty
├── baseline.py      least squares on the most correlated assets
├── metrics.py       the challenge metric
└── cli.py           the qrt2021 command
tests/               run on small synthetic data, no download needed
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

[MIT](LICENSE). The challenge data is not covered by this license.
