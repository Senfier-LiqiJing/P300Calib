"""Step 3: learning curves on the target users.

For every target subject, calibration words (Train runs) are added in a seeded random order to
reach each fraction of the pool; the Test runs are the fixed held-out test set.

  --domain within|cross : generic EEGNet / generic sLDA (0 %), fine-tuned EEGNet (all layers, head only)
  --domain none         : EEGNet from scratch and user-specific sLDA (calibration data only)

    python finetune.py --domain within --n-pre 80000 --seeds 0 1 2
    python finetune.py --domain none --seeds 0 1 2

Hyperparameter tuning: --target-study B (or A / C) runs the same procedure on the held-out
source participants, so the Study L test words are never used for tuning.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from p300.data import DOMAINS, ROOT, heldout_subjects, list_subjects, load_subject
from p300.models import EEGNet, fit_lda, lda_scores
from p300.train import DEVICE, evaluate, fit, predict, to_device
from pretrain import checkpoint_path

VAL_FRACTION = 0.2   # share of the selected calibration words used for early stopping (>= 1 word)


def default_subjects(target_study):
    if target_study == 'L':
        return list_subjects('L')
    domain = next(d for d, studies in DOMAINS.items() if target_study in studies)
    return [s for s in heldout_subjects(domain) if s[0] == target_study]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target-study', default='L')
    ap.add_argument('--subjects', nargs='+')
    ap.add_argument('--domain', choices=[*DOMAINS, 'none'], required=True)
    ap.add_argument('--n-pre', type=int, default=80000)
    ap.add_argument('--draws', type=int, nargs='+', default=[0])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--fractions', type=float, nargs='+', default=[0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument('--conds', nargs='+', help='restrict target runs to these conditions, e.g. CB RC')
    ap.add_argument('--ft-lr', type=float, default=1e-4)
    ap.add_argument('--head-lr', type=float, default=1e-3)
    ap.add_argument('--scratch-lr', type=float, default=1e-3)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--max-passes', type=int, default=100)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--dropout', type=float, default=0.5, help='dropout while training on calibration data')
    ap.add_argument('--pretrain-dir', default='exp/pretrain')
    ap.add_argument('--out', default='exp/results')
    args = ap.parse_args()

    subjects = args.subjects or default_subjects(args.target_study)
    if args.domain != 'none':
        leaked = [s for s in subjects if s[0] in DOMAINS[args.domain] and s not in heldout_subjects(args.domain)]
        assert not leaked, f'{leaked} were part of the {args.domain} pretraining pool'
        ckpts = {d: torch.load(checkpoint_path(ROOT / args.pretrain_dir, args.domain, args.n_pre, d),
                               map_location=DEVICE) for d in args.draws}
    fit_kw = dict(batch_size=args.batch_size, max_passes=args.max_passes, patience=args.patience)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = 'baselines' if args.domain == 'none' else f'{args.domain}_n{args.n_pre}'
    out_file = out_dir / f'{args.target_study}_{tag}.csv'

    rows = []
    for subject in subjects:
        subj = load_subject(subject)
        pool, test_runs = subj.run_ids('Train', args.conds), subj.run_ids('Test', args.conds)
        test = subj.mask(test_runs)
        X_test_np, X_test = subj.X[test], to_device(subj.X[test])
        base = dict(target=subject, domain=args.domain, n_pre=args.n_pre if args.domain != 'none' else 0)

        def record(method, scores, *, draw=-1, seed=-1, frac=0.0, n_words=0, n_epochs=0, train_s=0.0, passes=0):
            rows.append(dict(base, method=method, draw=draw, seed=seed, frac=frac, n_words=n_words,
                             n_epochs=n_epochs, train_s=train_s, passes=passes, **evaluate(scores, subj, test)))

        def pretrained(draw):
            net = EEGNet(**{**ckpts[draw]['model_kwargs'], 'dropout': args.dropout}).to(DEVICE)
            net.load_state_dict(ckpts[draw]['state_dict'])
            return net

        # 0 % calibration: the generic models as they are.
        if args.domain != 'none':
            for draw in args.draws:
                record('eegnet_generic', predict(pretrained(draw), X_test), draw=draw)
                lda = (ckpts[draw]['lda_w'].cpu().numpy(), ckpts[draw]['lda_b'])
                record('lda_generic', lda_scores(lda, X_test_np), draw=draw)

        for seed in args.seeds:
            # Same word order for every method of this (subject, seed), so comparisons are paired.
            order = np.random.default_rng([seed, int(subject.split('_')[1])]).permutation(pool)
            for frac in args.fractions:
                k = int(round(frac * len(order)))
                n_val = max(1, int(round(VAL_FRACTION * k)))
                assert k - n_val >= 1, f'{subject}: {k} calibration words is too few at {frac:.0%}'
                words, val_words, train_words = order[:k], order[:n_val], order[n_val:k]
                tr, va = subj.mask(train_words), subj.mask(val_words)
                Xtr, ytr = to_device(subj.X[tr], subj.y[tr])
                Xva, yva = to_device(subj.X[va], subj.y[va])
                info = dict(seed=seed, frac=frac, n_words=k)

                def train_and_record(method, net, lr, head_only=False, **kw):
                    log = fit(net, Xtr, ytr, Xva, yva, lr=lr, head_only=head_only, seed=seed, **fit_kw)
                    record(method, predict(net, X_test), n_epochs=int(tr.sum()), train_s=log['train_s'],
                           passes=log['passes'], **info, **kw)

                if args.domain == 'none':
                    torch.manual_seed(seed)
                    train_and_record('scratch', EEGNet(dropout=args.dropout).to(DEVICE), args.scratch_lr)
                    # sLDA needs no validation split: it uses all k words.
                    cal = subj.mask(words)
                    t0 = time.perf_counter()
                    lda = fit_lda(subj.X[cal], subj.y[cal])
                    record('lda_user', lda_scores(lda, X_test_np), n_epochs=int(cal.sum()),
                           train_s=time.perf_counter() - t0, **info)
                else:
                    for draw in args.draws:
                        train_and_record('ft_all', pretrained(draw), args.ft_lr, draw=draw)
                        train_and_record('ft_head', pretrained(draw), args.head_lr, head_only=True, draw=draw)

        pd.DataFrame(rows).to_csv(out_file, index=False)
        print(f'{subject}: {len(pool)} calibration words, {len(test_runs)} test words -> {out_file}')


if __name__ == '__main__':
    main()
