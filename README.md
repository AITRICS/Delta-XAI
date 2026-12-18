<div align="center">

# Delta-XAI: A Unified Framework for Explaining Prediction Changes in Online Time Series Monitoring

[Changhun Kim](https://changhun.kim)<sup>\*</sup>, Yechan Mun<sup>\*</sup>, [Hyeongwon Jang](https://hyeongwon-jang.github.io/), Eunseo Lee, Sangchul Hahn<sup>†</sup>, [Eunho Yang](https://mli.kaist.ac.kr/people/)<sup>†</sup>

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Equal advising

**International Conference on Learning Representations (ICLR), 2026**

[![Paper](https://img.shields.io/badge/arXiv-2511.23036-b31b1b)](https://arxiv.org/abs/2511.23036)
[![ICLR 2026](https://img.shields.io/badge/ICLR-2026-blue)](https://arxiv.org/abs/2511.23036)

</div>

**Delta-XAI** explains *why a prediction changed* between two consecutive monitoring windows,
`f(x_t2) - f(x_t1)`. Any feature-attribution method can be plugged in through
`PredictionDifferenceWrapper`, and we also propose **SWING** (Shifted Window Integrated Gradients).

<p align="center">
  <img src="https://changhun.kim/publications/delta-xai/featured.png" alt="Overview of SWING" width="100%">
</p>

## Contents

- [Quick start](#quick-start)
- [Installation](#installation)
- [Data](#data)
- [Classifiers](#classifiers)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Citation](#citation)

## Quick start

No dataset or checkpoint needed: wrap any classifier and explain its prediction change.

```python
import torch

from models.lstm import LSTM
from models.base import PredictionDifferenceWrapper
from explainer.base import ExplainerConfig
from explainer.swing import SWING

device = "cuda" if torch.cuda.is_available() else "cpu"
B, T, F = 8, 96, 42          # batch, time steps, features
WINDOW_SIZE, TD = 48, 1      # look-back window, time difference T2 - T1

# 1. Any classifier that takes (B, T, F) and has .predict(x, mask) -> probabilities
classifier = LSTM(num_inputs=F, num_classes=1)

# 2. Wrap it so that it outputs f(x_t2) - f(x_t1)
model = PredictionDifferenceWrapper(
    args=None, model=classifier, window_size=WINDOW_SIZE, time_difference=TD,
    feature_size=F, num_states=1,
)

# 3. Explain the prediction change with SWING
explainer = SWING(ExplainerConfig(
    device=device, window_size=WINDOW_SIZE, time_difference=TD,
    additional_args=dict(
        swing_overall_path="dual",       # "near" / "far" use a single baseline (w/o DPI)
        swing_baseline="carry_forward",  # "zero" removes the shifted baseline (w/o RBS)
        swing_path="dual",               # "linear" uses straight-line paths (w/o PHI)
        swing_n_samples=50,              # integration steps
        swing_td=1,                      # baseline distance d
    ),
))
explainer.set_model(model)

x = torch.randn(B, T, F, device=device)       # a toy time series
mask = torch.ones_like(x)                      # observation mask (1 = observed)
attribution = explainer.attribute((x, mask))   # (B, T, F)
```

## Installation

```bash
conda env create -f env.yaml -n deltaxai      # python 3.10.9, torch 1.13.1, captum 0.6.0
conda activate deltaxai
pip install python-dateutil==2.9.0.post0      # used by pandas but missing from env.yaml
```

<details>
<summary><b>TimeX / TimeX++ baselines (optional)</b></summary>

<br>

The paper used commit `f2ac77c` of [zichuan-liu/TimeXplusplus](https://github.com/zichuan-liu/TimeXplusplus):

```bash
git clone https://github.com/zichuan-liu/TimeXplusplus.git && cd TimeXplusplus && git checkout f2ac77c
pip install --no-deps -e .
pip install --no-deps reformer-pytorch==1.4.4 axial-positional-embedding==0.3.12 \
    local-attention==1.10.0 product-key-memory==0.3.0
```

> [!WARNING]
> Keep `--no-deps`. A plain `pip install reformer-pytorch` upgrades torch to 2.x and breaks the environment.
> The `pip check` warning about `axial-positional-embedding` can be ignored.

</details>

<details>
<summary><b>Pre-processing environment</b> (only to build the data from raw files)</summary>

<br>

[mimic3-benchmarks](https://github.com/YerevaNN/mimic3-benchmarks) and [NCL](https://github.com/ratschlab/ncl)
need old library versions:

```bash
conda create -n deltaxai-prep python=3.8 -y && conda activate deltaxai-prep
pip install pandas==2.0.3 numpy==1.20.3 scikit-learn==1.0.2 h5py==2.10.0 pyyaml tqdm
```

- `pandas>=2` reads the MIMIC-III GCS-eye value `"None"` as missing, as in the paper's build.
- `h5py` 2.x is needed: with 3.x, NCL crashes when saving the MIMIC-III column names.

</details>

## Data

| Dataset | Task | Access |
|---|---|---|
| [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) | Decompensation (death within 24 h) | Credentialed (CITI training + DUA) |
| [PhysioNet 2019](https://physionet.org/content/challenge-2019/1.0.0/) | Sepsis onset | Open (`training_setA/`, `training_setB/`) |

```
raw CSV/PSV ──(A) build_h5.sh──▶ non_scaled.h5 / scaled.h5 ──(B) make_deltaxai_data.py──▶ data/<dataset>/{train,val,test}.pkl
```

**(A) Raw files → h5** (in `deltaxai-prep`)

```bash
bash preprocessing/build_h5.sh mimic3        /path/to/mimic-iii-1.4      work/   # ~3.5 hours, ~15 GB
bash preprocessing/build_h5.sh physionet2019 /path/to/challenge-2019/training work/
```

The script runs mimic3-benchmarks (`ea0314c`) and NCL (`2763f76`) at the commits we used. MIMIC-III has 42
features and PhysioNet 2019 has 40.

**(B) h5 → Delta-XAI pickles** (in `deltaxai`)

```bash
python preprocessing/make_deltaxai_data.py --dataset mimic3o     --h5_dir work/h5/mimic3        --out_dir data/mimic3o
python preprocessing/make_deltaxai_data.py --dataset physionet19 --h5_dir work/h5/physionet2019 --out_dir data/physionet19
```

For every ICU stay and hour, the script stores the 96-hour window ending there, its label, and a change
mask. `train.pkl` is the fixed 10% subset used in the paper (only for training the generators of FIT,
WinIT, and TimeX, and the masks of Dynamask-style methods). At test time, 5 prediction points are drawn per
stay with the explainer seed.

> [!TIP]
> Each split is compared with the paper's data by its sha256 hash. You should see `MATCHES the paper data`.

## Classifiers

The black-box classifiers and the generators used in the paper are released in `pretrained/`:

```
pretrained/<mimic3o|physionet19>/{LSTM,CNN,Transformer}/model.best.pth.tar
pretrained/<mimic3o|physionet19>/{joint_generator,feature_generator}/      # FIT / WinIT generators
pretrained/<mimic3o|physionet19>/explainer_ckpt/{TimeX,TimeXPP}/<model>/   # trained TimeX / TimeX++ explainers
```

| Classifier | Data | Test AUROC | Test AUPRC |
|---|---|:---:|:---:|
| LSTM | MIMIC-III | 0.9037 | 0.3776 |
| LSTM | PhysioNet 2019 | 0.7704 | 0.0850 |

> [!IMPORTANT]
> `run.py` silently falls back to a random model if `--ckptpath` does not exist, so double-check the path.

To retrain them, run `bash scripts/reproduce/train_classifiers.sh`. Retrained models are close to, but not
bit-identical with, the released ones because of cuDNN non-determinism.

## Reproducing the experiments

| Script | Paper | Setting |
|---|---|---|
| `main_table.sh [dataset]` | Tables 2, 6 | 14 baselines + SWING, LSTM, `T2-T1 = 1` |
| `backbones.sh` | Table 8 | CNN / Transformer on MIMIC-III |
| `time_difference.sh` | Table 9 | `T2-T1` = 6 and 24 on MIMIC-III |
| `ablation.sh` | Table 3 | SWING ablations (RBS, DPI, PHI, baseline distance d) |
| `summarize.py` | All | Mean ± s.e. over seeds, compared with the paper |

```bash
bash scripts/reproduce/main_table.sh
bash scripts/reproduce/backbones.sh
bash scripts/reproduce/time_difference.sh
bash scripts/reproduce/ablation.sh
python scripts/reproduce/summarize.py output

# quick check (about 10 minutes on one GPU)
EXPLAINERS="IG SWING" SEEDS=0 bash scripts/reproduce/main_table.sh physionet19
```

Options: `GPUS="0 1 2"`, `JOBS_PER_GPU`, `SEEDS` (default `0 1 2 3 4`), `EXPLAINERS`, `DRY_RUN=1`.
Finished runs are skipped, so the scripts can be resumed.

> [!WARNING]
> Each run holds the full test set in memory (~25-30 GB of host RAM for `T2-T1 = 1`). Set `GPUS` and
> `JOBS_PER_GPU` to fit your RAM, not only your GPUs.

**Notes**
- With the released data and checkpoints, the scripts reproduce Tables 2, 6, 8, and 9 exactly, except two
  cells in Table 9 (WinIT at `T2-T1 = 6`, SWING at `T2-T1 = 24`).
- Keep the test batch sizes in the scripts: they matter for explainers that optimise masks batch-wise
  (Dynamask, Extrmask, ContraLSP, TimeX, ...).

## Citation

```bibtex
@inproceedings{kim2026delta-xai,
  title={{Delta-XAI: A Unified Framework for Explaining Prediction Changes in Online Time Series Monitoring}},
  author={Kim, Changhun and Mun, Yechan and Jang, Hyeongwon and Lee, Eunseo and Hahn, Sangchul and Yang, Eunho},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```
