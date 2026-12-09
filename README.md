# Delta-XAI

Code for **"Delta-XAI: A Unified Framework for Explaining Prediction Changes in Online Time Series
Monitoring"** (ICLR 2026, [arXiv:2511.23036](https://arxiv.org/abs/2511.23036)).

Delta-XAI explains *why a prediction changed* between two consecutive monitoring windows
(`f(x_t2) - f(x_t1)`). Any feature-attribution method can be plugged in through the
`PredictionDifferenceWrapper`; we also propose **SWING** (Shifted Window Integrated Gradients).

This README covers the full path from raw data to the paper's tables:

1. [Environment](#1-environment)
2. [Data: from raw MIMIC-III / PhysioNet 2019 to the Delta-XAI pickles](#2-data)
3. [Classifiers (black-box models)](#3-classifiers)
4. [Reproducing the paper's experiments](#4-reproducing-the-experiments)
5. [What has been verified](#5-what-has-been-verified)
6. [Quick-start (API)](#6-quick-start-api)

---

## 1. Environment

### Main environment (explainers, classifiers)
```bash
conda env create -f env.yaml -n deltaxai      # python 3.10.9, torch 1.13.1, captum 0.6.0
conda activate deltaxai
pip install python-dateutil==2.9.0.post0      # used by pandas but missing from env.yaml
```
`TimeX` and `TimeXPP` additionally need the TimeX++ package (`txai`). The paper used commit `f2ac77c`
of [zichuan-liu/TimeXplusplus](https://github.com/zichuan-liu/TimeXplusplus):
```bash
git clone https://github.com/zichuan-liu/TimeXplusplus.git && cd TimeXplusplus && git checkout f2ac77c
pip install --no-deps -e .
# --no-deps matters: a plain `pip install reformer-pytorch` upgrades torch to 2.x and breaks the environment
pip install --no-deps reformer-pytorch==1.4.4 axial-positional-embedding==0.3.12 \
    local-attention==1.10.0 product-key-memory==0.3.0
```
(`pip check` then warns that axial-positional-embedding wants torch>=2.0. TimeX/TimeXPP do not use it, and
they run with torch 1.13.1.) All other explainers run without TimeX++.

### Pre-processing environment (only needed to build the data from raw files)
The upstream pre-processing code ([mimic3-benchmarks](https://github.com/YerevaNN/mimic3-benchmarks),
[NCL](https://github.com/ratschlab/ncl)) needs old library versions:
```bash
conda create -n deltaxai-prep python=3.8 -y && conda activate deltaxai-prep
pip install pandas==2.0.3 numpy==1.20.3 scikit-learn==1.0.2 h5py==2.10.0 pyyaml tqdm
# pandas >= 2 matters: it reads the MIMIC-III GCS-eye value "None" as missing, as in the paper's build
#   (pandas 1.x keeps it and maps it to 1, changing that variable in ~14% of the stays).
# h5py 2.x matters: with h5py 3.x NCL crashes when it saves the MIMIC-III column names (dtype <U34).
# numpy 1.20.3 is the newest numpy that h5py 2.10 imports with and the oldest that pandas 2.0.3 accepts.
```

### Hardware used in the paper
8 x NVIDIA TITAN RTX (24 GB), 2 x Xeon Silver 4210, 256 GB RAM. The reproduction below was also run on
TITAN Xp (12 GB) GPUs with 125 GB RAM.

---

## 2. Data

Both datasets are hourly ICU time series. MIMIC-III is used for decompensation (death within 24 h),
PhysioNet 2019 for sepsis onset. Each instance is a pair of windows (`x_t1`, `x_t2 = x_t1` shifted by
`T2 - T1` hours); `run.py` builds those pairs on the fly from per-hour windows stored in pickles.

```
raw CSV/PSV ──(A) build_h5.sh──▶ non_scaled.h5 / scaled.h5 ──(B) make_deltaxai_data.py──▶ data/<dataset>/{train,val,test}.pkl
                (mimic3-benchmarks + NCL)                         (windows, change masks, hash check)
```

### 2.0 Download
| Dataset | Source | Access |
|---|---|---|
| MIMIC-III v1.4 | https://physionet.org/content/mimiciii/1.4/ | credentialed (CITI training + DUA) |
| PhysioNet/CinC Challenge 2019 | https://physionet.org/content/challenge-2019/1.0.0/ | open (`training_setA/`, `training_setB/`) |

### 2.1 (A) Raw files -> h5
```bash
conda activate deltaxai-prep
bash preprocessing/build_h5.sh mimic3        /path/to/mimic-iii-1.4      work/   # ~3.5 hours, ~15 GB
bash preprocessing/build_h5.sh physionet2019 /path/to/challenge-2019/training work/
# -> work/h5/{mimic3,physionet2019}/{non_scaled,scaled}.h5
```
The script clones mimic3-benchmarks (`ea0314c`) and NCL (`2763f76`) at the commits we used and runs:

* **MIMIC-III**: `extract_subjects -> validate_events -> extract_episodes_from_subjects ->
  split_train_and_test -> create_multitask -> split_train_val` (mimic3-benchmarks), then NCL
  `build_dataset.py` (42 input features).
* **PhysioNet 2019**: set A and B are merged into one folder, then NCL `build_dataset.py`
  (40 features).

The patient-level train/val/test split is the one produced by these upstream tools.

### 2.2 (B) h5 -> Delta-XAI pickles
```bash
conda activate deltaxai
python preprocessing/make_deltaxai_data.py --dataset mimic3o     --h5_dir work/h5/mimic3        --out_dir data/mimic3o
python preprocessing/make_deltaxai_data.py --dataset physionet19 --h5_dir work/h5/physionet2019 --out_dir data/physionet19
```
For every ICU stay and every hour `j` the script stores the 96-hour window ending at `j`, its label,
remaining time (`interval`: remaining length of stay for MIMIC-III, hours to sepsis onset / to discharge
for PhysioNet) and a *change mask* (1 where a value differs from the previous hour).
Hours with no change at all, or without a label, are skipped. Then:

* `test.pkl` / `val.pkl`: all windows (MIMIC-III test: 6,281 stays; PhysioNet test: 8,066 stays).
* `train.pkl`: the **fixed 10% subset** of training windows used in the paper. Its (stay, hour) list
  ships in `preprocessing/resources/<dataset>.npz`. The subset is only used to train the generators of
  FIT / WinIT / TimeX and the masks of Dynamask-style methods.

Each written split is hashed (`sha256` over its content) and compared with the hash of the file used in
the paper (`preprocessing/resources/data_hashes.json`). You should see `MATCHES the paper data`.

At explanation time `data/dataloader.py` draws **5 prediction points per test stay** with the explainer
seed (`--explainerseed`, seeds 0-4), e.g. 40,330 instances per seed for PhysioNet.
The sample is cached as `test_data_cache_5_<48+td>_<seed>.pkl` next to `test.pkl`.

#### Details worth knowing (all reproduced on purpose so the data are bit-identical to the paper's)
* **Patient order.** NCL lists files with `os.listdir`, so the h5 patient order depends on the file
  system. Because the 5-point test sampling depends on that order, the builder re-orders patients to the
  paper's order (shipped in `resources/`). `--keep_h5_order` disables this.
* **Zero windows.** Windows ending before hour 95 of a stay longer than 96 h are all zeros (a negative
  slice start in the original windowing). This affects ~4% of PhysioNet test windows and ~1.2% of
  sampled test instances. We kept it because the paper's numbers were computed with it.
* **PhysioNet `time_to_sepsis`.** The paper's PhysioNet h5 has two label columns
  (`time_to_sepsis`, `sepsis`), while stock NCL writes only `sepsis`. `make_deltaxai_data.py` rebuilds the
  first column: `max(onset - j, 0)` for septic stays, `n - 1 - j` otherwise. This was checked on every
  row. It becomes `interval`, which drives the test-point sampling.
* **The `AUROC` printed by `run.py`** is computed on the *prediction difference* (the wrapped model), not
  on the classifier itself. It is not a measure of classifier quality (see §3 for that).

---

## 3. Classifiers

The black-box classifiers used in the paper are released in `pretrained/`:
```
pretrained/<mimic3o|physionet19>/{LSTM,CNN,Transformer}/model.best.pth.tar
pretrained/<mimic3o|physionet19>/{joint_generator,feature_generator}/   # FIT / WinIT generators
pretrained/<mimic3o|physionet19>/explainer_ckpt/{TimeX,TimeXPP}/<model>/  # trained TimeX / TimeX++ explainers
```
**Use these to reproduce the tables.** `run.py` silently continues with a random model if the
`--ckptpath` does not exist, so double-check the path.

| Classifier | Data | Test AUROC | Test AUPRC |
|---|---|---|---|
| LSTM | MIMIC-III (decompensation) | 0.9037 | 0.3776 |
| LSTM | PhysioNet 2019 (sepsis)    | 0.7704 | 0.0850 |

(per-hour test windows, 48 h input, as produced with `--variant classifier` below; verified with
`python -m classifier.train_lstm --eval_only`).

### Re-training from scratch
```bash
# 48-hour windows without subsampling, as used for the LSTM
python preprocessing/make_deltaxai_data.py --dataset physionet19 --h5_dir work/h5/physionet2019 \
    --out_dir data/physionet19_classifier --variant classifier
python preprocessing/make_deltaxai_data.py --dataset mimic3o --h5_dir work/h5/mimic3 \
    --out_dir data/mimic3o_classifier --variant classifier

bash scripts/reproduce/train_classifiers.sh                       # LSTM, CNN, Transformer on both datasets
MODELS=LSTM bash scripts/reproduce/train_classifiers.sh physionet19
```
* **LSTM** (`classifier/train_lstm.py`, `models/lstm.py`): last 48 h, BCE loss, AdamW (lr 1e-3),
  cosine annealing with warm restarts (T0=10, Tmult=2), batch 1024, seed 567, 70 epochs, best
  validation AUROC.
* **CNN / Transformer** (`run.py --train`): Adam (lr 1e-3), 30 epochs, seed 42, early stopping on
  validation AUROC, trained on the 96 h pickles of §2.2.

Retraining on GPUs gives a close but not bit-identical model (cuDNN non-determinism). Use the released
checkpoints when you need the paper's numbers exactly. For MIMIC-III, the released LSTM was trained on an
earlier build of the MIMIC-III h5 in which ~0.8% of the stays differ, so `--variant classifier` cannot
reproduce its training data exactly (no reference hash is shipped for it). PhysioNet matches exactly.

---

## 4. Reproducing the experiments

All scripts live in `scripts/reproduce/`, are run from the repository root inside the `deltaxai`
environment, and use the released checkpoints and the data of §2.2.

| Script | Paper | Setting |
|---|---|---|
| `main_table.sh [dataset]` | Table 2 (MIMIC-III), Table 6 (PhysioNet) | 14 baselines + SWING, LSTM, `T2-T1 = 1` |
| `backbones.sh` | Table 8 | CNN / Transformer on MIMIC-III, IG, DeepLIFT, AFO, WinIT, TIMING, SWING |
| `time_difference.sh` | Table 9 | `T2-T1` = 6 and 24 on MIMIC-III |
| `ablation.sh` | Table 3 | SWING ablations (RBS, DPI, PHI, baseline distance d), `T2-T1 = 24` |
| `train_classifiers.sh` | §3 | re-train the classifiers |
| `summarize.py` | all of the above | mean ± s.e. over seeds, compared with the paper's numbers |

```bash
bash scripts/reproduce/main_table.sh                 # everything in Tables 2 and 6 (5 seeds)
bash scripts/reproduce/backbones.sh
bash scripts/reproduce/time_difference.sh
bash scripts/reproduce/ablation.sh
python scripts/reproduce/summarize.py output          # prints the tables + max |ours - paper|

# a quick check (about 10 minutes on one GPU):
EXPLAINERS="IG SWING" SEEDS=0 bash scripts/reproduce/main_table.sh physionet19
```
Environment variables: `GPUS="0 1 2"` (default: all), `JOBS_PER_GPU`, `SEEDS` (default `0 1 2 3 4`),
`EXPLAINERS`, `DATA_ROOT` (`data`), `CKPT_ROOT` (`pretrained`), `OUT_ROOT` (`output`), and `DRY_RUN=1`
to only print the commands. Finished runs (with a `results.csv`) are skipped, so the scripts can be
resumed. Each run holds the full test set in memory (~25-30 GB of host RAM for
`T2-T1 = 1`), so set `GPUS`/`JOBS_PER_GPU` to fit your RAM, not only your GPUs. Failed runs are listed at the end; their log is in `<run dir>/stdout.log`.

The test batch sizes in the scripts are the ones used for the paper. They matter for explainers that
optimise masks batch-wise (Dynamask, Extrmask, ContraLSP, TimeX, ...), so keep them to reproduce
the numbers. They are: `T2-T1 = 1` → 1000 (LIME 10000); `T2-T1 = 6, 24` → 100; CNN WinIT 100; Transformer
WinIT 10.

**Notes per table**
* Tables 2, 6, 8, 9: running the scripts with the released data and checkpoints reproduces the paper's
  numbers exactly (`summarize.py` difference 0.00), with two exceptions in Table 9: WinIT at
  `T2-T1 = 6` (no archived run matches the reported row) and SWING at `T2-T1 = 24` (difference ≤ 0.17 in
  the ×10³ metrics).
* LIME in Tables 2 / 6 was averaged over 4 (MIMIC-III) / 2 (PhysioNet) seeds because of its cost. Set
  `SEEDS` accordingly to match exactly.
* Table 3 (ablation): the raw outputs were not archived. `ablation.sh` implements each row from its
  definition in Appendix H (`--swing_baseline zero` = w/o RBS, `--swing_path linear` = w/o PHI,
  `--swing_overall_path cross` = w/o DPI, `--swing_td d`). These rows have not been checked one by one
  against the paper.
* Not covered by the scripts: Table 5 (synthetic data), Table 7 (MIMIC-III with 24 h / 72 h windows),
  Tables 10-12 (OOD / class-shift splits, Activity data). These use data artifacts that are not part of
  this pipeline.

---

## 5. What has been verified

Starting from the NCL h5 files used for the paper and the code in this repository:

| Item | Result |
|---|---|
| PhysioNet, **raw psv -> `build_h5.sh` -> `make_deltaxai_data.py`**: `test/val/train.pkl` and the 3 classifier pickles | all 6 sha256 identical to the paper's files |
| MIMIC-III, **raw MIMIC-III v1.4 CSVs -> `build_h5.sh` -> `make_deltaxai_data.py`**: `test/val/train.pkl` | all 3 sha256 identical to the paper's files (needs pandas >= 2 in the prep env, see §1) |
| PhysioNet `test.pkl` (312,078 windows, 8,066 stays) | sha256 identical to the paper's file |
| PhysioNet test samples, seeds 0 and 3 (40,330 instances each) | bit-identical to the paper's caches |
| PhysioNet `val.pkl` (247,283) / `train.pkl` subset (99,273) | identical |
| MIMIC-III `test.pkl` (523,200 windows, 6,221 stays with a valid hour) | rebuilt from the h5; sha256 identical |
| MIMIC-III `val.pkl` (530,638) / `train.pkl` subset (237,773) | identical |
| PhysioNet LSTM training data (`--variant classifier`, 706,361 / 177,441 / 220,099) | identical content |
| MIMIC-III LSTM training data | ~0.8% of stays differ (earlier h5 build); see §3 |
| Released LSTM checkpoints | identical to the ones used for the paper (md5); test AUROC in §3 |
| `run.py` with regenerated data + released checkpoints, seed 0: SWING (MIMIC-III, PhysioNet), IG (PhysioNet) | all 11 metrics equal to the paper's run (max abs. diff 3e-6) |
| TimeX, TimeXPP (PhysioNet, seed 0) on pickles built from raw psv, released TimeX checkpoints | all 11 metrics equal to the paper's run (max abs. diff 9e-7) |
| same, IG on MIMIC-III | 8 of 11 metrics equal; Prediction Preservation 33.68 vs 33.58 (x10^-3), its area 14.10 vs 14.01, all-importance correlation 0.1735 vs 0.1744 (see note below) |
| Tables 2, 6, 8, 9 from the archived raw outputs via `summarize.py` | identical except the two Table 9 cells above |


**About the remaining differences.** The runs are deterministic on a given machine: two IG runs on
MIMIC-III gave bit-identical results. Across GPUs they are not. With the same data and checkpoint, the
LSTM's mean prediction on the test set already differs at the 7th–8th significant digit between the paper's
GPUs (TITAN RTX, Turing) and ours (TITAN Xp, Pascal), because different cuDNN kernels are used. SWING and
most explainers are insensitive to this. IG on MIMIC-III amplifies it in the preservation metrics. Expect
differences of this size (< 1%) on other hardware.

---

## 6. Quick-start (API)
1. Load the MIMIC-III dataset:
```python
from data.dataloader import Mimic3o

params = dict(vis=False, train=False, traingen=False)
dataset = Mimic3o(params, data_path="data/mimic3o", testbs=128)
```
2. Create an `ExplanationRunner` and initialise the target model (LSTM). The model is wrapped by
   `PredictionDifferenceWrapper`:
```python
from run import ExplanationRunner

# output_path for result saving and ckpt_path for the model checkpoint
runner = ExplanationRunner(args, dataset, device, output_path, ckpt_path)
runner.init_model(**model_args)
runner.load_model(True)
```
3. Compute the feature attribution:
```python
runner.clean_up(clean_importance=True, clean_explainer=True, clean_model=True)
runner.get_explainers(args, 'SWING')
runner.set_model_for_explainer(set_eval=True)
runner.run_attributes()

importances = runner.importances
```

