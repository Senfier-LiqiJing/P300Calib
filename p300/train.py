"""Training loop with early stopping, inference and the two evaluation metrics."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# cuDNN autotuning: ~3.5x faster passes at batch size 256. Must be on before the first forward pass.
torch.backends.cudnn.benchmark = True


def to_device(X, y=None):
    X = torch.from_numpy(X).to(DEVICE)
    return X if y is None else (X, torch.from_numpy(y.astype(np.float32)).to(DEVICE))


def _sync():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def predict(net, X, batch_size=8192):
    """Logits for a tensor of epochs already on DEVICE."""
    net.eval()
    return torch.cat([net(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]).cpu().numpy()


def fit(net, Xtr, ytr, Xva, yva, *, lr, batch_size, max_passes, patience, head_only=False, seed=0):
    """Adam + class-weighted BCE; keeps the weights of the pass with the best validation AUC.

    head_only freezes the convolutional feature extractor (including its BatchNorm statistics)
    and trains the linear classifier head alone.
    """
    for p in net.features.parameters():
        p.requires_grad_(not head_only)
    opt = torch.optim.Adam(net.head.parameters() if head_only else net.parameters(), lr=lr)
    pos_weight = (1 - ytr.mean()) / ytr.mean()
    gen = torch.Generator(device=Xtr.device).manual_seed(seed)
    yva_np = yva.cpu().numpy()

    best_auc, best_pass, best_state = -1.0, 0, None
    _sync()
    t0 = time.perf_counter()
    for n_pass in range(1, max_passes + 1):
        net.train()
        if head_only:
            net.features.eval()
        perm = torch.randperm(len(Xtr), generator=gen, device=Xtr.device)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:        # BatchNorm cannot train on a single sample
                continue
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(Xtr[idx]), ytr[idx], pos_weight=pos_weight)
            loss.backward()
            opt.step()
        auc = float(roc_auc_score(yva_np, predict(net, Xva)))
        if auc > best_auc:
            best_auc, best_pass = auc, n_pass
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        elif n_pass - best_pass >= patience:
            break
    _sync()
    train_s = time.perf_counter() - t0
    net.load_state_dict(best_state)
    return dict(train_s=train_s, passes=n_pass, best_pass=best_pass, val_auc=best_auc)


def char_accuracy(scores, subj, mask):
    """Character selection accuracy: per character trial, sum the epoch scores of the flashes that
    lit each character and pick the character with the largest total."""
    key = subj.run[mask].astype(np.int64) * 10_000 + subj.trial[mask]
    target, flashed = subj.target[mask], subj.flashed[mask]
    correct = []
    for k in np.unique(key):
        m = key == k
        total = np.where(flashed[m].any(0), scores[m] @ flashed[m], -np.inf)   # ignore characters never lit
        correct.append(np.argmax(total) == target[m][0] - 1)
    return float(np.mean(correct))


def evaluate(scores, subj, mask):
    """Epoch-level ROC AUC (primary) and character selection accuracy (secondary) on masked epochs."""
    return dict(auc=float(roc_auc_score(subj.y[mask], scores)), char_acc=char_accuracy(scores, subj, mask))
