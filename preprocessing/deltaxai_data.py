"""Shared helpers to turn the NCL h5 files into Delta-XAI pickles.

The functions below are a faithful, documented re-implementation of the four post-processing scripts
that were used to build the data of the paper (``h5_to_pickle.py`` -> ``add_mask.py`` -> ``transforming.py``
[-> ``rm_last_missing.py``]). They intentionally keep the original behaviour, including its quirks, so
that the generated files are identical to the ones used in the paper (see README, "Known quirks").
"""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Tuple

import numpy as np

DATASETS = {
    # name used by Delta-XAI : (NCL dataset name, number of features)
    "mimic3o": ("mimic3", 42),
    "physionet19": ("physionet2019", 40),
}


def episode_digest(arr: np.ndarray) -> int:
    """64-bit content digest of one ICU stay (used to tell apart stays that share an id in MIMIC-III)."""
    return int.from_bytes(hashlib.blake2b(np.ascontiguousarray(arr, dtype=np.float32).tobytes(),
                                          digest_size=8).digest(), "little")


def load_split(h5_dir: str, split: str, patient_order: np.ndarray | None = None,
               patient_digest: np.ndarray | None = None):
    """Load one split of ``scaled.h5`` as per-stay arrays (``h5_to_pickle.py``).

    Args:
        h5_dir: Folder containing ``scaled.h5`` produced by NCL ``build_dataset.py``.
        split: ``train``, ``val`` or ``test``.
        patient_order: Optional array of patient ids. The NCL builders iterate over ``os.listdir`` so the
            patient order of the h5 depends on the file system. Passing the order shipped in
            ``preprocessing/resources`` restores the exact order used in the paper.
        patient_digest: Optional ``episode_digest`` of every entry of ``patient_order``. In MIMIC-III one
            id can label several stays (several rows of ``patient_windows``); the digest picks the right
            one. Without it, repeated ids are matched in order of appearance.

    Returns:
        pids (list[int]), data (list[np.ndarray T x F, float32]), labels (list[np.ndarray T x C, float32])
    """
    import h5py

    with h5py.File(f"{h5_dir}/scaled.h5", "r") as h5:
        data_all = h5["data"][split][:]
        lab_all = h5["labels"][split][:]
        windows = h5["patient_windows"][split][:]
    rows = [(int(w[2]), int(w[0]), int(w[1]) + 1) for w in windows]
    if patient_order is None:
        sel = rows
    else:
        use_digest = patient_digest is not None
        pool = {}
        for pid, a, b in rows:
            key = (pid, episode_digest(data_all[a:b])) if use_digest else pid
            pool.setdefault(key, []).append((pid, a, b))
        sel = []
        refs = zip(patient_order.tolist(), patient_digest.tolist()) if use_digest else \
            ((p, None) for p in patient_order.tolist())
        missing = 0
        for pid, dig in refs:
            cand = pool.get((int(pid), int(dig)) if use_digest else int(pid))
            if not cand:
                missing += 1
                continue
            sel.append(cand.pop(0))
        extra = sum(len(v) for v in pool.values())
        if missing or extra:
            raise ValueError(f"[{split}] stays in the h5 differ from the reference: {missing} missing, "
                             f"{extra} unexpected. Was the h5 built from the same raw data / benchmark version?")
    pids = [p for p, _, _ in sel]
    data = [data_all[a:b] for _, a, b in sel]
    labels = [lab_all[a:b] for _, a, b in sel]
    if lab_all.shape[1] == 1:  # stock NCL PhysioNet build: only the sepsis label
        labels = [add_time_to_sepsis(l) for l in labels]
    return pids, data, labels


def add_time_to_sepsis(lab: np.ndarray) -> np.ndarray:
    """Prepend the ``time_to_sepsis`` column used in the paper's PhysioNet h5 (``tasks = [time_to_sepsis, sepsis]``).

    The paper's h5 was built with a variant of NCL that also stored, for every hour ``j`` of a stay of length
    ``n``: hours until sepsis onset ``max(onset - j, 0)`` for septic stays, remaining hours ``n - 1 - j``
    otherwise. Stock NCL only stores the sepsis label, so it is reconstructed here (checked on every row of
    the original h5). It ends up as ``interval`` in the pickles and drives the test-point sampling.
    """
    y = lab[:, 0]
    j = np.arange(len(y))
    if np.nanmax(y) > 0:
        t = np.maximum(int(np.argmax(y == 1)) - j, 0)
    else:
        t = len(y) - 1 - j
    return np.stack([t.astype(lab.dtype), y], axis=1)


def change_mask(d: np.ndarray) -> np.ndarray:
    """``add_mask.py``: an entry is 'observed' when its (forward-filled, scaled) value changed w.r.t. the
    previous hour. The first row is the raw value itself (non-zero -> 1)."""
    m = d.copy()
    m[1:] = m[1:] - m[:-1]
    m[m != 0] = 1.0
    return m


def window(arr: np.ndarray, jdx: int, win: int) -> np.ndarray:
    """``transforming.py`` windowing, kept verbatim.

    NOTE: for ``jdx < win - 1`` the start index is negative, which Python interprets from the end of the
    stay. For stays longer than ``win`` this yields an empty slice (-> all-zero window); for shorter stays
    it drops the first rows. This is the behaviour of the original data and is kept on purpose.
    """
    d = arr[jdx - (win - 1):jdx + 1]
    if len(d) < win:
        d = np.concatenate((np.zeros((win - len(d), d.shape[1])), d), 0)
    return d


def enumerate_instances(data: List[np.ndarray], labels: List[np.ndarray], masks: List[np.ndarray],
                        win: int, rm_last_missing: bool) -> List[Tuple[int, int]]:
    """Return the (patient index, hour index) pairs kept by ``transforming.py`` (+ ``rm_last_missing.py``)."""
    out = []
    for i in range(len(data)):
        m_i, l_i = masks[i], labels[i]
        for j in range(len(data[i])):
            if m_i[j].sum() == 0:
                continue
            if np.isnan(l_i[j]).sum() > 0:
                continue
            if rm_last_missing and window(m_i, j, win)[-1].sum() == 0:
                continue
            out.append((i, j))
    return out


def build_split(pids, data, labels, masks, instances: Iterable[Tuple[int, int]], win: int,
                with_interval: bool = True) -> Dict[str, list]:
    """Materialise the selected instances in the pickle layout expected by ``data/dataloader.py``."""
    out = {"pid": [], "data": [], "label": [], "mask": []}
    if with_interval:
        out["interval"] = []
    for i, j in instances:
        out["pid"].append(pids[i])
        out["data"].append(window(data[i], j, win))
        out["mask"].append(window(masks[i], j, win))
        out["label"].append(labels[i][j][-1])
        if with_interval:
            out["interval"].append(labels[i][j][0])
    return out


def content_hash(split: Dict[str, Iterable]) -> str:
    """Order-sensitive SHA-256 of a split's content (independent of container types and float64/float32
    storage). Used to check generated files against the files used in the paper."""
    h = hashlib.sha256()
    keys = ["pid", "label", "interval"] if "interval" in split else ["pid", "label"]
    n = len(split["pid"])
    h.update(np.int64(n).tobytes())
    for k in keys:
        h.update(np.asarray(split[k], dtype=np.float64).tobytes())
    for k in ["data", "mask"]:
        for a in split[k]:
            h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float32)).tobytes())
    return h.hexdigest()
