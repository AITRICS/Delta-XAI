"""Train the LSTM classifier used as the main backbone in the paper.

This is a faithful port of the training script that produced the released checkpoints
(``ckpt/{mimic3o,physionet19}/LSTM/model.best.pth.tar``). Everything that influences the result is
kept as in the original: data layout (48-hour windows from ``make_deltaxai_data.py --variant classifier``),
seed 567, the order of RNG consumption (seed -> data loaders -> model init), AdamW with lr 1e-3 and the
PyTorch default weight decay (0.01), cosine annealing with warm restarts (T_0=10, T_mult=2) stepped every
epoch, batch size 1024, BCE on sigmoid outputs and model selection on validation AUROC.

usage:
    python -m classifier.train_lstm --data mimic3o --train_pkl data/mimic3o_classifier/train.pkl \
        --val_pkl data/mimic3o_classifier/val.pkl --save_dir ckpt_retrained/mimic3o/LSTM
    # evaluate a checkpoint
    python -m classifier.train_lstm --data mimic3o --val_pkl data/mimic3o_classifier/test.pkl \
        --checkpoint ckpt/mimic3o/LSTM/model.best.pth.tar --eval_only
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchmetrics import AUROC, AveragePrecision
from torchmetrics.classification import BinaryF1Score

from models.lstm import LSTM

NUM_FEATURES = {"mimic3o": 42, "physionet19": 40}


class WindowDataset(Dataset):
    def __init__(self, pkl_path: str, num_timesteps: int = 48):
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        self.pid, self.label, self.data = d["pid"], d["label"], d["data"]
        self.num_timesteps = num_timesteps

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.pid[index], self.data[index][-self.num_timesteps:], self.label[index]


def scores(pred: torch.Tensor, truth: torch.Tensor):
    auroc = AUROC(task="binary")(pred, truth.long()).item()
    auprc = AveragePrecision(task="binary")(pred, truth.long()).item()
    f1 = max(BinaryF1Score().to(pred.device)((pred > t / 100.0).float(), truth).item() for t in range(1, 100))
    return auroc, auprc, f1


def run_epoch(model, loader, loss_func, optimizer=None):
    train = optimizer is not None
    model.train(train)
    preds, truths, losses = [], [], []
    for _, data, label in loader:
        data = data.float().cuda()
        label = label.float().cuda()
        output = model(data, predict_mode=True)  # sigmoid output, as in the original model
        if output.dim() > 1:
            output = output.squeeze()
        loss = loss_func(output, label)
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
        preds.append(output.detach())
        truths.append(label)
    return float(np.mean(losses)), scores(torch.cat(preds), torch.cat(truths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=list(NUM_FEATURES))
    ap.add_argument("--train_pkl")
    ap.add_argument("--val_pkl", required=True, help="validation pkl (or the evaluation pkl with --eval_only)")
    ap.add_argument("--save_dir", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--seed", type=int, default=567)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--t_0", type=int, default=10)
    ap.add_argument("--t_mult", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=70)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cudnn.deterministic = True
    np.random.seed(args.seed)
    random.seed(args.seed)

    if not args.eval_only:
        train_loader = DataLoader(WindowDataset(args.train_pkl), shuffle=True, drop_last=False,
                                  batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(WindowDataset(args.val_pkl), shuffle=not args.eval_only, drop_last=False,
                            batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)

    model = LSTM(NUM_FEATURES[args.data], 1)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model_state"])
    model = model.cuda()
    torch.cuda.manual_seed_all(args.seed)
    cudnn.benchmark = True
    loss_func = nn.BCELoss()

    if args.eval_only:
        with torch.no_grad():
            loss, (auroc, auprc, f1) = run_epoch(model, val_loader, loss_func)
        print(json.dumps({"pkl": args.val_pkl, "loss": loss, "AUROC": auroc, "AUPRC": auprc, "F1": f1}))
        return

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)  # default weight_decay (0.01), as in the paper
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=args.t_0, T_mult=args.t_mult,
                                                               eta_min=0)
    os.makedirs(args.save_dir, exist_ok=True)
    best, log = 0.0, []
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_scores = run_epoch(model, train_loader, loss_func, optimizer)
        with torch.no_grad():
            va_loss, va_scores = run_epoch(model, val_loader, loss_func)
        scheduler.step()
        rec = {"epoch": epoch, "train_loss": tr_loss, "train_AUROC": tr_scores[0], "train_AUPRC": tr_scores[1],
               "val_loss": va_loss, "val_AUROC": va_scores[0], "val_AUPRC": va_scores[1], "val_F1": va_scores[2]}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        state = {"model_state": model.state_dict(), "epoch": epoch, "score": tuple(torch.tensor(s) for s in va_scores)}
        torch.save(state, os.path.join(args.save_dir, f"model.{epoch}.pth.tar"))
        if va_scores[0] > best:
            best = va_scores[0]
            torch.save(state, os.path.join(args.save_dir, "model.best.pth.tar"))
        with open(os.path.join(args.save_dir, "train_log.json"), "w") as f:
            json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
