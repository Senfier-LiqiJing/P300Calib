"""The two classifiers: EEGNet-8,2 and shrinkage LDA."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from .data import CHANNELS, N_TIMES

LDA_WIN = 12   # LDA decimation: average over 12-sample (~47 ms) windows -> 8 x 17 = 136 features


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al. 2018). Input (batch, channels, times), output one logit per epoch."""

    def __init__(self, n_chans=len(CHANNELS), n_times=N_TIMES, F1=8, D=2, F2=16, kern_len=128, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            # temporal convolution (kernel = half the sampling rate)
            nn.Conv2d(1, F1, (1, kern_len), padding=(0, kern_len // 2), bias=False),
            nn.BatchNorm2d(F1),
            # depthwise spatial convolution: D spatial filters per temporal filter
            nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            # separable convolution
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
            nn.Flatten())
        with torch.no_grad():
            n_features = self.features(torch.zeros(1, 1, n_chans, n_times)).shape[1]
        self.head = nn.Linear(n_features, 1)

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1))).squeeze(1)


def lda_features(X, win=LDA_WIN):
    """Decimate in time by block averaging, then flatten channels x time."""
    n, c, t = X.shape
    t -= t % win
    return X[:, :, :t].reshape(n, c, t // win, win).mean(-1).reshape(n, -1)


def fit_lda(X, y):
    """Shrinkage LDA (Ledoit-Wolf). Returns the linear scorer (w, b)."""
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(lda_features(X), y)
    return lda.coef_[0].astype(np.float32), np.float32(lda.intercept_[0])


def lda_scores(wb, X):
    w, b = wb
    return lda_features(X) @ w + b
