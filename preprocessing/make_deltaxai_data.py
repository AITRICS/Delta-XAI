"""Build the Delta-XAI pickles (``train.pkl``, ``val.pkl``, ``test.pkl``) from the NCL h5 files.

Two variants are produced (hash-verified against the files used in the paper, see README for the one exception):

* ``explain`` (default) -> ``data/<dataset>/{train,val,test}.pkl`` read by ``run.py``.
  96-hour windows ending at every hour of every ICU stay. ``train.pkl`` is the fixed 10% subset of the
  training windows that was used in the paper (list shipped in ``preprocessing/resources``).
* ``classifier`` -> files used to train the LSTM classifiers released with the paper
  (48-hour windows, windows whose last hour has no change are removed, no subsampling).
  For MIMIC-III this variant cannot be matched exactly: the LSTM was trained on an earlier build of the
  MIMIC-III h5 (~0.8% of the stays differ), so no reference hash is shipped for it.

Usage:
    python preprocessing/make_deltaxai_data.py --dataset mimic3o --h5_dir <ncl_out>/mimic3 \
        --out_dir data/mimic3o
    python preprocessing/make_deltaxai_data.py --dataset physionet19 --h5_dir <ncl_out>/physionet2019 \
        --out_dir data/physionet19_classifier --variant classifier

Every written split is hashed and compared to the hash of the file used in the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deltaxai_data import (DATASETS, build_split, change_mask, content_hash,  # noqa: E402
                           enumerate_instances, load_split)

RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
VARIANTS = {
    #            window, rm_last_missing, subsample train
    "explain": (96, False, True),
    "classifier": (48, True, False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(DATASETS))
    parser.add_argument("--h5_dir", required=True, help="folder with NCL scaled.h5")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--variant", default="explain", choices=list(VARIANTS))
    parser.add_argument("--splits", nargs="+", default=["test", "val", "train"])
    parser.add_argument("--keep_h5_order", action="store_true",
                        help="do not re-order patients to the reference order (output will not match hashes)")
    args = parser.parse_args()

    win, rm_last, subsample = VARIANTS[args.variant]
    res = np.load(os.path.join(RES_DIR, f"{args.dataset}.npz"))
    with open(os.path.join(RES_DIR, "data_hashes.json")) as f:
        ref_hashes = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)

    ok = True
    for split in args.splits:
        t0 = time.time()
        order_key = f"{args.variant}_order_{split}"
        order = None if args.keep_h5_order or order_key not in res.files else res[order_key]
        digest_key = order_key.replace("_order_", "_digest_")
        stay_digest = res[digest_key] if order is not None and digest_key in res.files else None
        pids, data, labels = load_split(args.h5_dir, split, order, stay_digest)
        masks = [change_mask(d) for d in data]
        inst = enumerate_instances(data, labels, masks, win, rm_last)
        if split == "train" and subsample:
            if order is None:
                raise SystemExit("the train subset needs the reference patient order (drop --keep_h5_order)")
            pos = {(i, j): k for k, (i, j) in enumerate(inst)}  # i indexes the reference stay order
            sub = zip(res["train_subset_stay"].tolist(), res["train_subset_hour"].tolist())
            inst = [inst[pos[(i, j)]] for i, j in sub]
        out = build_split(pids, data, labels, masks, inst, win, with_interval=args.variant == "explain")
        digest = content_hash(out)
        ref = ref_hashes.get(args.dataset, {}).get(args.variant, {}).get(split)
        match = ref == digest
        ok &= match or ref is None
        path = os.path.join(args.out_dir, f"{split}.pkl")
        with open(path, "wb") as f:
            pickle.dump(out, f, protocol=4)
        print(f"[{args.dataset}/{args.variant}/{split}] {len(out['pid'])} windows, "
              f"{len(set(out['pid']))} stays, {int(np.nansum(out['label']))} positives -> {path} "
              f"({time.time() - t0:.0f}s)\n    sha256={digest}  "
              f"{'MATCHES the paper data' if match else 'no reference hash available (see README)' if ref is None else 'DOES NOT match the paper data (ref=' + str(ref) + ')'}")
        del out, data, labels, masks, inst
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
