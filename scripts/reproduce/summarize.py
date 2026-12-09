"""Summarise reproduction runs as in the paper (mean ± standard error over seeds, metrics x 1e3 except the
correlation) and compare them with the published numbers.

usage: python scripts/reproduce/summarize.py [OUT_ROOT=output] [--csv summary.csv]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

COLS = ["Prediction Difference", "Area Under Prediction Difference", "Macro Prediction Difference",
        "Area Under Macro Prediction Difference", "Prediction Preservation", "Area Under Prediction Preservation",
        "Macro Prediction Preservation", "Area Under Macro Prediction Preservation",
        "Correlation Coefficient in All Importances"]
SHORT = ["CPD", "AUPD", "MPD", "AUMPD", "CPP", "AUPP", "MPP", "AUMPP", "Corr"]
RUN_RE = re.compile(r"(?P<model>[A-Za-z]+)_(?P<data>mimic3o|physionet19)_(?P<explainer>\w+?)_(?P<seed>\d+)"
                    r"_samples_5_td_(?P<td>\d+)_top_points_50_top_ratio_0\.01_use_top_points_True(?P<suffix>.*)")

T2 = {  # Table 2: MIMIC-III, LSTM, td=1
    "LIME": [2.26, 1.72, 13.78, 7.70, 32.46, 14.26, 33.45, 15.30, 0.02],
    "GradSHAP": [13.73, 9.05, 16.68, 11.19, 32.97, 13.96, 30.13, 11.95, 0.14],
    "IG": [13.42, 9.10, 16.14, 11.31, 33.55, 13.97, 29.46, 10.85, 0.17],
    "DeepLIFT": [13.58, 9.42, 16.03, 11.25, 35.96, 14.61, 31.53, 11.41, 0.19],
    "FO": [13.14, 9.92, 17.79, 12.92, 44.02, 22.32, 16.92, 6.24, 0.26],
    "AFO": [13.24, 9.30, 17.16, 11.95, 36.13, 16.64, 24.13, 9.32, 0.28],
    "FIT": [3.40, 2.70, 7.11, 6.14, 35.52, 17.55, 12.07, 10.19, 0.06],
    "WinIT": [19.64, 12.25, 24.87, 15.45, 29.22, 13.05, 26.11, 11.92, 0.21],
    "Dynamask": [11.72, 7.56, 13.15, 8.25, 53.07, 26.22, 49.80, 24.26, 0.04],
    "Extrmask": [16.66, 10.47, 17.51, 10.63, 29.91, 15.13, 29.64, 14.84, 0.08],
    "ContraLSP": [12.88, 8.69, 18.00, 11.11, 41.62, 21.17, 42.67, 21.94, 0.03],
    "TimeX": [16.99, 11.45, 19.45, 12.45, 50.34, 24.11, 51.06, 24.50, 0.03],
    "TimeXPP": [11.12, 7.00, 13.14, 7.76, 34.21, 13.72, 32.34, 13.08, 0.03],
    "TIMING": [14.99, 9.71, 16.50, 11.53, 31.22, 13.36, 27.19, 10.24, 0.19],
    "SWING": [23.87, 16.23, 22.27, 15.52, 17.76, 5.85, 18.20, 6.06, 0.40],
}
T6 = {  # Table 6: PhysioNet 2019, LSTM, td=1
    "LIME": [0.29, 0.21, 1.83, 1.02, 3.66, 1.82, 3.96, 2.09, -0.08],
    "GradSHAP": [1.60, 0.93, 2.52, 1.50, 3.48, 1.64, 3.75, 1.86, 0.02],
    "IG": [2.68, 1.54, 3.00, 1.93, 3.19, 1.43, 3.43, 1.61, 0.11],
    "DeepLIFT": [2.72, 1.60, 2.87, 1.86, 3.06, 1.35, 3.38, 1.56, 0.16],
    "FO": [1.17, 0.78, 2.75, 1.80, 4.63, 3.13, 2.44, 1.13, 0.02],
    "AFO": [1.87, 1.16, 2.88, 1.86, 3.12, 1.48, 3.28, 1.55, 0.15],
    "FIT": [0.71, 0.48, 1.10, 0.91, 3.81, 1.96, 1.30, 1.02, 0.00],
    "WinIT": [1.86, 1.10, 2.85, 1.66, 3.88, 2.02, 3.12, 1.64, 0.06],
    "Dynamask": [1.69, 1.11, 2.05, 1.36, 4.98, 2.77, 4.74, 2.59, 0.06],
    "Extrmask": [1.16, 0.72, 1.91, 1.11, 4.04, 2.41, 3.98, 2.36, 0.05],
    "ContraLSP": [0.73, 0.34, 2.47, 1.32, 5.32, 2.93, 5.35, 2.97, 0.04],
    "TimeX": [0.74, 0.36, 1.96, 1.00, 5.33, 2.77, 5.49, 2.89, -0.03],
    "TimeXPP": [1.76, 1.06, 2.07, 1.19, 3.99, 1.81, 4.02, 1.82, 0.05],
    "TIMING": [2.73, 1.56, 3.02, 1.94, 3.12, 1.41, 3.38, 1.60, 0.13],
    "SWING": [3.10, 1.96, 2.81, 1.78, 2.27, 0.93, 2.38, 1.01, 0.32],
}
PAPER = {("LSTM", "mimic3o", e, 1, ""): v for e, v in T2.items()}
PAPER.update({("LSTM", "physionet19", e, 1, ""): v for e, v in T6.items()})
PAPER.update({  # Table 8 (CNN / Transformer), Table 9 (td = 6 / 24), Table 3 (ablation, td = 24)
    ("CNN", "mimic3o", "IG", 1, ""): [28.68, 16.83, 32.16, 20.25, 41.37, 19.08, 37.25, 15.63, 0.24],
    ("CNN", "mimic3o", "DeepLIFT", 1, ""): [29.59, 17.60, 32.14, 20.29, 41.69, 19.13, 37.68, 15.65, 0.28],
    ("CNN", "mimic3o", "AFO", 1, ""): [20.64, 13.42, 32.35, 20.16, 50.97, 25.25, 34.30, 14.49, 0.30],
    ("CNN", "mimic3o", "WinIT", 1, ""): [23.15, 13.35, 32.69, 18.44, 55.61, 25.09, 42.21, 19.95, 0.23],
    ("CNN", "mimic3o", "TIMING", 1, ""): [29.80, 17.26, 32.33, 20.45, 40.54, 18.86, 36.10, 15.26, 0.26],
    ("CNN", "mimic3o", "SWING", 1, ""): [44.02, 27.85, 40.36, 25.86, 24.47, 8.23, 24.97, 8.44, 0.53],
    ("Transformer", "mimic3o", "IG", 1, ""): [16.33, 9.77, 15.26, 10.42, 33.52, 14.58, 27.42, 10.42, 0.15],
    ("Transformer", "mimic3o", "DeepLIFT", 1, ""): [15.11, 9.87, 15.40, 10.53, 33.24, 14.13, 28.24, 10.40, 0.14],
    ("Transformer", "mimic3o", "AFO", 1, ""): [14.61, 10.22, 17.51, 12.06, 37.26, 18.10, 23.78, 9.23, 0.23],
    ("Transformer", "mimic3o", "WinIT", 1, ""): [17.20, 10.04, 23.99, 14.12, 34.44, 16.04, 25.92, 12.36, 0.12],
    ("Transformer", "mimic3o", "TIMING", 1, ""): [22.53, 12.59, 15.95, 10.94, 31.53, 14.04, 25.78, 10.01, 0.18],
    ("Transformer", "mimic3o", "SWING", 1, ""): [25.50, 16.38, 23.71, 15.84, 17.57, 5.98, 18.05, 6.30, 0.26],
    ("LSTM", "mimic3o", "IG", 6, ""): [44.17, 26.92, 45.53, 29.23, 91.67, 39.68, 76.67, 28.60, 0.22],
    ("LSTM", "mimic3o", "DeepLIFT", 6, ""): [42.00, 25.91, 44.50, 28.54, 100.64, 41.62, 84.92, 30.38, 0.19],
    ("LSTM", "mimic3o", "AFO", 6, ""): [35.21, 22.98, 47.47, 30.01, 106.36, 49.81, 65.85, 25.13, 0.22],
    ("LSTM", "mimic3o", "WinIT", 6, ""): [52.98, 28.48, 19.19, 10.47, 91.22, 43.19, 83.18, 41.23, 0.14],
    ("LSTM", "mimic3o", "TIMING", 6, ""): [52.76, 30.71, 47.30, 30.32, 87.90, 38.52, 72.48, 27.26, 0.23],
    ("LSTM", "mimic3o", "SWING", 6, ""): [51.46, 33.55, 55.64, 35.81, 61.90, 20.75, 63.95, 21.90, 0.29],
    ("LSTM", "mimic3o", "IG", 24, ""): [45.75, 26.81, 40.79, 26.37, 103.48, 48.12, 77.63, 29.38, 0.20],
    ("LSTM", "mimic3o", "DeepLIFT", 24, ""): [40.53, 24.80, 40.16, 25.96, 109.50, 49.11, 83.81, 30.47, 0.18],
    ("LSTM", "mimic3o", "AFO", 24, ""): [31.04, 20.46, 42.44, 26.92, 120.00, 61.17, 64.36, 25.25, 0.18],
    ("LSTM", "mimic3o", "TIMING", 24, ""): [58.83, 32.38, 42.52, 27.42, 97.93, 46.75, 72.36, 27.82, 0.22],
    ("LSTM", "mimic3o", "SWING", 24, ""): [41.07, 26.46, 50.58, 32.29, 60.29, 21.60, 64.43, 23.87, 0.21],
    ("LSTM", "mimic3o", "SWING", 24, "_abl_wo_RBS_PHI"): [45.82, 26.85, 40.85, 26.31, 104.05, 48.43, 77.94, 29.56, 0.20],
    ("LSTM", "mimic3o", "SWING", 24, "_abl_wo_RBS"): [40.25, 24.39, 46.71, 29.10, 79.70, 31.29, 82.59, 33.33, 0.16],
    ("LSTM", "mimic3o", "SWING", 24, "_abl_wo_DPI"): [55.01, 32.39, 53.09, 33.08, 71.01, 26.12, 76.26, 29.29, 0.19],
    ("LSTM", "mimic3o", "SWING", 24, "_abl_d0"): [33.80, 20.11, 48.98, 29.78, 82.28, 33.99, 83.69, 33.31, 0.11],
    ("LSTM", "mimic3o", "SWING", 24, "_abl_d3"): [42.00, 26.00, 47.49, 29.74, 68.53, 25.60, 71.88, 27.54, 0.19],
    ("LSTM", "mimic3o", "SWING", 24, "_abl_d5"): [41.98, 25.65, 47.18, 29.44, 72.31, 27.88, 74.62, 29.11, 0.18],
    ("LSTM", "mimic3o", "SWING", 24, "_abl_d10"): [41.02, 24.94, 46.89, 29.23, 76.55, 29.96, 78.11, 31.04, 0.17],
})


def load(out_root):
    rows = []
    for f in glob.glob(os.path.join(out_root, "*", "*", "results.csv")):
        m = RUN_RE.fullmatch(f.split(os.sep)[-3])
        if not m:
            continue
        df = pd.read_csv(f)
        r = df.iloc[-1]
        rows.append({**m.groupdict(), **{s: r[c] for s, c in zip(SHORT, COLS)}})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["seed"] = df["seed"].astype(int)
    df["td"] = df["td"].astype(int)
    for s in SHORT[:-1]:
        df[s] = df[s] * 1e3
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root", nargs="?", default="output")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    df = load(args.out_root)
    if df.empty:
        print(f"no results under {args.out_root}")
        return
    keys = ["model", "data", "explainer", "td", "suffix"]
    g = df.groupby(keys)
    mean, sem, n = g[SHORT].mean(), g[SHORT].sem(), g["seed"].nunique()
    lines = []
    for key in mean.index:
        rep = " ".join(f"{mean.loc[key, s]:.2f}±{0 if np.isnan(sem.loc[key, s]) else sem.loc[key, s]:.2f}"
                       for s in SHORT)
        ref = PAPER.get(key)
        if ref is None:
            cmp = "(no paper value)"
        else:
            diff = np.abs(np.round(mean.loc[key].values.astype(float), 2) - np.array(ref))
            cmp = f"max|diff| vs paper = {diff.max():.2f}" + ("  (seeds incomplete)" if n.loc[key] < 5 else "")
        lines.append((*key, n.loc[key], rep, cmp))
    out = pd.DataFrame(lines, columns=keys + ["n_seeds", " ".join(SHORT), "comparison"])
    with pd.option_context("display.max_rows", None, "display.max_colwidth", None, "display.width", 250):
        print(out.to_string(index=False))
    if args.csv:
        out.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
