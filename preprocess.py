"""Step 1: EDF runs -> per-subject epoch cache (data/cache/<subject>.npz).

    python preprocess.py --studies A B C L
"""
import argparse

import numpy as np
from joblib import Parallel, delayed

from p300.data import build_subject_cache, list_subjects, preprocess_run, subject_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--studies', nargs='+', default=['A', 'B', 'C', 'L'])
    ap.add_argument('--jobs', type=int, default=16)
    args = ap.parse_args()

    with Parallel(n_jobs=args.jobs) as pool:
        for study in args.studies:
            n_epochs, n_targets, isis = 0, 0, []
            subjects = list_subjects(study)
            for subject in subjects:
                runs = pool(delayed(preprocess_run)(f) for f in subject_files(subject))
                build_subject_cache(subject, runs)
                n_epochs += sum(len(r['y']) for r in runs)
                n_targets += sum(int(r['y'].sum()) for r in runs)
                isis += [r['isi'] for r in runs]
            print(f'Study {study}: {len(subjects)} subjects, {n_epochs} epochs, '
                  f'target ratio {n_targets / n_epochs:.3f}, '
                  f'raw flash spacing {1000 * np.nanmin(isis):.0f}-{1000 * np.nanmax(isis):.0f} ms')


if __name__ == '__main__':
    main()
