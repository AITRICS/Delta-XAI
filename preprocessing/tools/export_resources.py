"""(Maintainers only) Export the small reference files in ``preprocessing/resources`` from the original
artifacts of the paper. Users do not need to run this; it documents where the resources come from.

For each dataset it stores
  * ``explain_order_<split>``    : patient order of the original ``scaled.h5`` (the NCL builders follow
                                   ``os.listdir`` order, which is file-system dependent)
  * ``explain_digest_<split>``   : content digest of each of those stays (MIMIC-III ids are not unique)
  * ``classifier_order_<split>`` : patient order of the pickles used to train the released LSTM classifiers
  * ``train_subset_stay/hour``   : the 10% of training windows (stay index, hour index) used in ``train.pkl``
and writes the content hash of every original pickle to ``data_hashes.json``.

usage: python export_resources.py --dataset mimic3o --h5_dir ORIG_H5_DIR --explain_dir ORIG_EXPLAIN_PKL_DIR \
           --classifier_dir ORIG_CLASSIFIER_PKL_DIR
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deltaxai_data import change_mask, content_hash, enumerate_instances, episode_digest, load_split, window  # noqa: E402

RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resources")


def first_occurrence_order(pids):
    seen, order = set(), []
    for p in pids:
        p = int(p)
        if p not in seen:
            seen.add(p)
            order.append(p)
    return np.array(order, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--h5_dir", required=True)
    ap.add_argument("--explain_dir", required=True)
    ap.add_argument("--classifier_dir", default=None,
                    help="omit when the classifier pickles cannot be regenerated from this h5 (MIMIC-III, see README)")
    ap.add_argument("--explain_test", default=None, help="override path of the explain-variant test pickle")
    args = ap.parse_args()

    import h5py
    out, hashes = {}, {"explain": {}, "classifier": {}}
    with h5py.File(f"{args.h5_dir}/scaled.h5", "r") as h5:
        for split in ["train", "val", "test"]:
            w = h5["patient_windows"][split][:]
            d = h5["data"][split][:]
            out[f"explain_order_{split}"] = w[:, 2].astype(np.int64)
            out[f"explain_digest_{split}"] = np.array([episode_digest(d[a:b + 1]) for a, b in w[:, :2]],
                                                      dtype=np.uint64)
            del d

    variants = [("explain", args.explain_dir)] + ([("classifier", args.classifier_dir)] if args.classifier_dir else [])
    if not args.classifier_dir:
        del hashes["classifier"]
    for variant, folder in variants:
        for split in ["test", "val", "train"]:
            path = os.path.join(folder, f"{split}.pkl")
            if variant == "explain" and split == "test" and args.explain_test:
                path = args.explain_test
            with open(path, "rb") as f:
                ref = pickle.load(f)
            hashes[variant][split] = content_hash(ref)
            if variant == "classifier":
                out[f"classifier_order_{split}"] = first_occurrence_order(ref["pid"])
            if variant == "explain" and split == "train":
                # locate every window of the subset in the full enumeration (exact content match)
                pids, data, labels = load_split(args.h5_dir, "train", out["explain_order_train"],
                                                out["explain_digest_train"])
                masks = [change_mask(d) for d in data]
                inst = enumerate_instances(data, labels, masks, 96, False)
                cand = {}
                for i, j in inst:
                    cand.setdefault((pids[i], float(np.float32(labels[i][j][0]))), []).append((i, j))
                sub_stay, sub_hour, used = [], [], set()
                for k in range(len(ref["pid"])):
                    x = np.asarray(ref["data"][k], dtype=np.float32)
                    for i, j in cand[(int(ref["pid"][k]), float(np.float32(ref["interval"][k])))]:
                        if (i, j) not in used and np.array_equal(window(data[i], j, 96).astype(np.float32), x):
                            used.add((i, j)); sub_stay.append(i); sub_hour.append(j)
                            break
                    else:
                        raise RuntimeError(f"train window {k} not found in the h5 enumeration")
                out["train_subset_stay"] = np.array(sub_stay, dtype=np.int64)  # index into explain_order_train
                out["train_subset_hour"] = np.array(sub_hour, dtype=np.int32)
            print(args.dataset, variant, split, len(ref["pid"]), hashes[variant][split], flush=True)
            del ref

    os.makedirs(RES_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(RES_DIR, f"{args.dataset}.npz"), **out)
    hp = os.path.join(RES_DIR, "data_hashes.json")
    allh = json.load(open(hp)) if os.path.exists(hp) else {}
    allh[args.dataset] = hashes
    json.dump(allh, open(hp, "w"), indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
