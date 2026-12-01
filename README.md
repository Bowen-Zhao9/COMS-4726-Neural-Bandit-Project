# COMS-4726-Neural-Bandit-Project
This repo is for the purpose of the final project of Columbia University FA 26 COMS 4726 Deep Learning for Data Science.

We reproduce Figure 1 of [**A Neural Networks Committee for the Contextual Bandit Problem**](https://arxiv.org/abs/1409.8191) (Allesiardo et al., 2014) on the Forest Cover Type dataset, then propose three improvements to the NeuralBandit committee and evaluate them with an ablation study.

## Setup

```bash
pip install -r requirements.txt
```

The code is pure NumPy (plus pandas for data loading and matplotlib for plots). The Forest Cover Type dataset is downloaded from UCI and preprocessed automatically by `reproduce/data.py` on the first run (stored in `reproduce/data/`, which is git-ignored).

All commands below are run from the repository root. Every `run.py` accepts `--T`, `--seeds`, `--jobs` and `--out`; the defaults (T = 2.5M steps, 10 seeds, stationary and non-stationary streams) are the settings used for the stored results. A full run takes a long time, but it is not needed to regenerate the plots: the per-seed cumulative-regret curves of every experiment are stored in each `results/` directory.

## Structure of the repo

```
reproduce/                 baseline: paper reproduction (Figure 1)
improvement/
  shared_committee/        improvement 1: hidden layer shared across actions
  logit_bce/               improvement 2: logit output + binary cross-entropy loss
  adamw/                   improvement 3: AdamW instead of SGD
ablation/                  all 8 on/off combinations of the three improvements
paper/                     final report (LaTeX source and PDF)
requirements.txt
```

### Reproduce (baseline)
Scripts and interim results to reproduce Figure 1 of the paper.

- `data.py`: Forest Cover Type with 94 binary features and 7 classes (= actions), as in Sec. 5 of the paper.
- `bandits.py`: NeuralBandit2 and NeuralBandit3 (EXP3 committees of NeuralBandit1 MLPs), LinUCB and Random.
- `run.py`: plays each bandit on the stationary and non-stationary streams and saves the cumulative regret.
- `plot.py`: draws `figure1.png` from `reproduce/results/`.

```bash
python reproduce/run.py --T 50000 --seeds 2 --out reproduce/results_smoke   # smoke test
python reproduce/run.py                                                     # full experiment
python reproduce/plot.py                                                    # -> reproduce/figure1.png
```

### Improvements (proposed method)
Each improvement changes one component of NB2/NB3 and keeps everything else identical to `reproduce/bandits.py` (same initial weights per seed, same streams, same EXP3 committees), so its effect can be compared directly with the baseline.

| Directory | Change | Model code | Figure |
|---|---|---|---|
| `improvement/shared_committee` | Each NeuralBandit1 model uses one MLP with a hidden layer shared by all actions (one output per action) instead of one MLP per action, with about the same number of weights. | `shared_hidden.py` | `shared_hidden.png` |
| `improvement/logit_bce` | The MLP outputs a logit trained with binary cross-entropy instead of a sigmoid output trained with the quadratic loss, which removes the vanishing `o(1-o)` gradient factor. | `logit_bce.py` | `logit_bce.png` |
| `improvement/adamw` | The networks are updated with AdamW (learning rates 1e-3, 3e-3, 1e-2; weight decay 1e-4) instead of SGD. | `adamw.py`, `adamw_bandit.py` | `adamw.png` |

```bash
python improvement/shared_committee/run.py   # likewise logit_bce/run.py, adamw/run.py
python improvement/shared_committee/plot.py  # likewise logit_bce/plot.py, adamw/plot.py
```

The run configuration of the AdamW experiment is saved in `improvement/adamw/results/config.json`. Unit tests for the AdamW implementation (no dataset download needed):

```bash
python -m improvement.adamw.test
```

### Ablation
`ablation/` evaluates all 8 on/off combinations of the three improvements for NB2 and NB3. The single-improvement rows and the baseline reuse the results above; `run.py` only runs the 4 combinations by default (`--configs` selects others).

```bash
python ablation/run.py
python ablation/plot.py
```

`plot.py` writes:
- `ablation_final.png`: final cumulative regret of every configuration (mean over seeds, 95% t-interval)
- `ablation_curves.png`: cumulative regret curves
- `ablation_reduction.png`: regret reduction relative to the baseline
- `ablation_summary.csv` / `ablation_table.png`: summary table (mean/std regret, reduction with CI, accuracy)

### Paper
`paper/` contains the final report, *Modernizing NeuralBandit with Shared Representations, BCE, and AdamW*.

- `Final_report.tex`: LaTeX source (ACM `sigconf` template).
- `refs.bib`: bibliography.
- `Final_report.pdf`: compiled report.

The report includes its figures from `../reproduce/` and `../ablation/`, so compile it from inside `paper/`:

```bash
cd paper && latexmk -pdf Final_report.tex
```

## Results

Final cumulative regret at T = 2.5M (mean over 10 seeds, from `ablation/ablation_summary.csv`):

| Algorithm | Stream | Baseline | Shared + BCE + AdamW | Reduction |
|---|---|---|---|---|
| NB2 | stationary | 360,753 | 298,933 | 17.1% |
| NB2 | non-stationary | 575,266 | 356,008 | 38.1% |
| NB3 | stationary | 370,826 | 309,104 | 16.6% |
| NB3 | non-stationary | 525,585 | 362,013 | 31.1% |

Combining all three improvements gives the lowest regret in every setting. See `ablation/ablation_summary.csv` for every configuration.
