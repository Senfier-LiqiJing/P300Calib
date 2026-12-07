"""Step 2: generic models. For each draw, sample N epochs from a source domain and train
a generic EEGNet and a generic shrinkage LDA on the same sample.

    python pretrain.py --domain within --n-epochs 80000
    python pretrain.py --domain cross  --n-epochs 80000
"""
import argparse
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from p300.data import DOMAINS, ROOT, domain_subjects, load_subject
from p300.models import EEGNet, fit_lda, lda_scores
from p300.train import DEVICE, fit, to_device


def checkpoint_path(out_dir, domain, n_epochs, draw):
    return out_dir / f'{domain}_n{n_epochs}_draw{draw}.pt'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', choices=list(DOMAINS), required=True)
    ap.add_argument('--n-epochs', type=int, default=80000)
    ap.add_argument('--draws', type=int, nargs='+', default=[0])
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--max-passes', type=int, default=100)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--dropout', type=float, default=0.25)
    ap.add_argument('--out', default='exp/pretrain')
    args = ap.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Held-out source participants never enter a draw: they are the early-stopping
    # validation set here and the pseudo-target users for hyperparameter tuning.
    train_subjects, held_subjects = domain_subjects(args.domain)
    train = [load_subject(s) for s in train_subjects]
    held = [load_subject(s) for s in held_subjects]
    X_pool, y_pool = np.concatenate([s.X for s in train]), np.concatenate([s.y for s in train])
    X_val, y_val = np.concatenate([s.X for s in held]), np.concatenate([s.y for s in held])
    Xva, yva = to_device(X_val, y_val)
    print(f'{args.domain}: pool {len(y_pool)} epochs from {len(train)} subjects; '
          f'validation {len(y_val)} epochs from held-out {held_subjects}')

    model_kwargs = dict(dropout=args.dropout)
    for draw in args.draws:
        idx = np.sort(np.random.default_rng(draw).choice(len(y_pool), args.n_epochs, replace=False))
        X, y = X_pool[idx], y_pool[idx]

        t0 = time.perf_counter()
        lda = fit_lda(X, y)
        lda_s = time.perf_counter() - t0
        lda_auc = float(roc_auc_score(y_val, lda_scores(lda, X_val)))

        torch.manual_seed(draw)
        net = EEGNet(**model_kwargs).to(DEVICE)
        Xtr, ytr = to_device(X, y)
        log = fit(net, Xtr, ytr, Xva, yva, lr=args.lr, batch_size=args.batch_size,
                  max_passes=args.max_passes, patience=args.patience, seed=draw)
        del Xtr, ytr

        torch.save(dict(state_dict=net.state_dict(), model_kwargs=model_kwargs,
                        lda_w=torch.from_numpy(lda[0]), lda_b=float(lda[1]),
                        args=vars(args), draw=draw, eegnet=log, lda_val_auc=lda_auc, lda_train_s=lda_s),
                   checkpoint_path(out_dir, args.domain, args.n_epochs, draw))
        print(f'  draw {draw}: EEGNet val AUC {log["val_auc"]:.4f} (pass {log["best_pass"]}/{log["passes"]}, '
              f'{log["train_s"]:.1f}s) | sLDA val AUC {lda_auc:.4f} ({lda_s:.2f}s)')


if __name__ == '__main__':
    main()
