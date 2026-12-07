"""bigP3BCI loading: EDF run -> filtered, z-scored, labelled epochs, cached per subject."""
import re
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data/bigP3BCI/bigP3BCI-data'
CACHE_DIR = ROOT / 'data/cache'

CHANNELS = ['Fz', 'Cz', 'P3', 'Pz', 'P4', 'PO7', 'PO8', 'Oz']
BAND_HZ = (0.5, 30.0)
N_TIMES = 205          # 0-800 ms at 256 Hz
TARGET_ISI_S = 0.25    # flash spacing of Studies B and L
TRIAL_GAP_S = 1.0      # a pause longer than this between flashes starts a new character

DOMAINS = {'within': ['B'], 'cross': ['A', 'C']}   # pretraining source domains
N_HELDOUT = 3          # source participants kept out of pretraining (validation / tuning)
_CHAR_CHANNEL = re.compile(r'.+_\d+_\d+')           # e.g. "A_1_1": 1 while that character is lit


def preprocess_run(path):
    """One EDF run (= one copy-spelling word) -> epochs, labels and flash metadata."""
    raw = mne.io.read_raw_edf(path, preload=True, verbose='ERROR')
    names, data, fs = raw.ch_names, raw.get_data(), raw.info['sfreq']
    row = {n: i for i, n in enumerate(names)}

    # Band-pass the continuous signal (zero-phase), then z-score each channel over the run.
    eeg = data[[row['EEG_' + c] for c in CHANNELS]]
    sos = butter(4, BAND_HZ, btype='band', fs=fs, output='sos')
    eeg = sosfiltfilt(sos, eeg, axis=1)
    eeg = (eeg - eeg.mean(1, keepdims=True)) / eeg.std(1, keepdims=True)

    # Flash onsets = rising edges of StimulusBegin; drop epochs that run past the end.
    begin = data[row['StimulusBegin']] > 0
    onset = np.flatnonzero(~begin[:-1] & begin[1:]) + 1
    onset = onset[onset + N_TIMES <= eeg.shape[1]]
    char_rows = [i for n, i in row.items() if _CHAR_CHANNEL.fullmatch(n) and not n.startswith('EEG_')]
    if len(onset) == 0:
        return dict(X=np.zeros((0, len(CHANNELS), N_TIMES), np.float32), y=np.zeros(0, np.uint8),
                    trial=np.zeros(0, np.int16), target=np.zeros(0, np.int16),
                    flashed=np.zeros((0, len(char_rows)), bool), isi=np.nan)

    trial = np.cumsum(np.r_[0, np.diff(onset) / fs > TRIAL_GAP_S])
    isi = float(np.median(np.diff(onset)) / fs) if len(onset) > 1 else np.nan
    if isi < 0.75 * TARGET_ISI_S:
        # 125 ms studies (A, C): keep every other flash within each character trial.
        pos_in_trial = np.arange(len(onset)) - np.searchsorted(trial, trial)
        keep = pos_in_trial % 2 == 0
        onset, trial = onset[keep], trial[keep]

    return dict(
        X=np.stack([eeg[:, o:o + N_TIMES] for o in onset]).astype(np.float32),
        y=(data[row['StimulusType']][onset] > 0).astype(np.uint8),      # 1 = flash contained the target
        trial=trial.astype(np.int16),                                    # character index within the run
        target=data[row['CurrentTarget']][onset].astype(np.int16),      # 1-based index into char channels
        flashed=(data[char_rows][:, onset] > 0).T,                       # (n_epochs, n_chars)
        isi=isi)


def list_subjects(study):
    return sorted(p.name for p in (RAW_DIR / f'Study{study}').iterdir() if p.is_dir())


def subject_files(subject):
    return sorted((RAW_DIR / f'Study{subject[0]}' / subject).rglob('*.edf'))


def build_subject_cache(subject, runs):
    """Concatenate the preprocessed runs of one subject and save them as one .npz."""
    files = subject_files(subject)
    assert len(files) == len(runs)
    parts = [f.relative_to(RAW_DIR).parts for f in files]   # Study, subject, session, phase, cond, ..., file
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # A few runs use a larger speller matrix (e.g. 7x6 in B_01): pad to the widest one.
    n_chars = max(r['flashed'].shape[1] for r in runs)
    flashed = [np.pad(r['flashed'], ((0, 0), (0, n_chars - r['flashed'].shape[1]))) for r in runs]
    np.savez(
        CACHE_DIR / f'{subject}.npz',
        **{k: np.concatenate([r[k] for r in runs]) for k in ('X', 'y', 'trial', 'target')},
        flashed=np.concatenate(flashed),
        run=np.concatenate([np.full(len(r['y']), i, np.int16) for i, r in enumerate(runs)]),
        run_file=np.array([f.name for f in files]),
        run_session=np.array([p[2] for p in parts]),
        run_phase=np.array([p[3] for p in parts]),
        run_cond=np.array([p[4] for p in parts]),
        run_isi=np.array([r['isi'] for r in runs]))


@dataclass
class Subject:
    name: str
    X: np.ndarray        # (n_epochs, 8, 205) float32
    y: np.ndarray        # (n_epochs,) 0/1
    run: np.ndarray      # (n_epochs,) index into `runs`; one run = one word
    trial: np.ndarray    # (n_epochs,) character index within the run
    target: np.ndarray   # (n_epochs,) 1-based target character
    flashed: np.ndarray  # (n_epochs, n_chars) which characters were lit
    runs: pd.DataFrame   # one row per run: file, session, phase, cond, isi

    def run_ids(self, phase=None, conds=None):
        """Runs (words) of a phase ('Train' / 'Test'), optionally restricted to some conditions."""
        keep = np.ones(len(self.runs), bool)
        if phase is not None:
            keep &= (self.runs.phase == phase).to_numpy()
        if conds:
            keep &= self.runs.cond.isin(conds).to_numpy()
        return np.flatnonzero(keep)

    def mask(self, run_ids):
        return np.isin(self.run, run_ids)


def load_subject(subject):
    z = np.load(CACHE_DIR / f'{subject}.npz')
    runs = pd.DataFrame({k: z['run_' + k] for k in ('file', 'session', 'phase', 'cond', 'isi')})
    return Subject(subject, z['X'], z['y'], z['run'], z['trial'], z['target'], z['flashed'], runs)


def heldout_subjects(domain):
    """Source participants excluded from every pretraining draw (fixed, independent of the draw)."""
    subjects = [s for study in DOMAINS[domain] for s in list_subjects(study)]
    rng = np.random.default_rng(2026)
    return sorted(rng.choice(subjects, N_HELDOUT, replace=False).tolist())


def domain_subjects(domain):
    """(training subjects, held-out subjects) of a pretraining source domain."""
    held = heldout_subjects(domain)
    train = [s for study in DOMAINS[domain] for s in list_subjects(study) if s not in held]
    return train, held
