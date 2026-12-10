"""Duration ablation for Table 14 (correctness task).

Refits the random forest of the main experiment on the same folds and the same
training subjects, with the descriptor set of the stored run (position and
velocity moments), in three variants: with recording duration, without it, and
on duration alone. Each variant is scored at the stored per-fold operating
point. A single-threshold classifier on recording length is reported as well.

The with-duration variant must reproduce the stored random-forest predictions;
the script prints the largest difference so that this can be checked.

    python duration_ablation.py --data <path>/SkeletonData/RawData --pred v3/v3_correct --seed 0
"""
import argparse, json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold


def moments(X):
    """Per-joint statistics of position and velocity (no trajectory-shape terms)."""
    v = np.diff(X, axis=1)
    f = [X.mean(1), X.std(1), X.max(1) - X.min(1), v.mean(1), v.std(1), np.abs(v).max(1)]
    return np.concatenate([q.reshape(len(X), -1) for q in f], axis=1)


def split_off_subjects(idx, subject, frac, rng):
    subs = np.unique(subject[idx]); rng.shuffle(subs)
    n = max(1, int(round(frac * len(subs))))
    held = set(subs[:n].tolist())
    m = np.array([s in held for s in subject[idx]])
    return idx[~m], idx[m]


def replay(X, y, subject, duration, pred, seed, k=5, inner_k=3):
    """Folds and fit subsets exactly as run_experiment2.py draws them."""
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    rows = []
    F = moments(X); D = duration.reshape(-1, 1).astype(F.dtype)
    variants = {'with duration': np.concatenate([F, D], axis=1),
                'duration removed': F, 'duration alone': D}
    for fold, (tr, te) in enumerate(sgk.split(np.zeros(len(y)), y, groups=subject)):
        inner = StratifiedGroupKFold(n_splits=inner_k, shuffle=True, random_state=seed)
        for itr, _ in inner.split(np.zeros(len(tr)), y[tr], groups=subject[tr]):
            split_off_subjects(tr[itr], subject, 0.15, rng)      # same draws as the main run
        fi, _ = split_off_subjects(tr, subject, 0.15, rng)
        rng.uniform(0, 1, len(tr))                               # the main run's energy draw
        thr = 0.5; stored = None
        if pred is not None:
            thr = float(json.loads((pred / f'threshold_fold{fold}.json').read_text()))
            stored = np.load(pred / 'predictions' / 'random_forest' / f'fold{fold}.npz')
            assert np.array_equal(stored['y_true'], y[te]), 'fold membership differs from the stored run'
        r = {'fold': fold, 'thr': thr}
        for name, feats in variants.items():
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                        class_weight='balanced', random_state=seed)
            rf.fit(feats[fi], y[fi])
            p = rf.predict_proba(feats[te])[:, list(rf.classes_).index(1)]
            yp = (p >= thr).astype(int)
            r[name] = ((yp == y[te]).mean() * 100, balanced_accuracy_score(y[te], yp) * 100)
            if name == 'with duration' and stored is not None:
                r['maxdiff'] = float(np.abs(stored['y_score'][:, 1] - p).max())
        # single threshold on recording length, chosen on the training fold
        best = max((((duration[tr] > t).astype(int) == y[tr]).mean(), t) for t in np.unique(duration[tr]))[1]
        yp = (duration[te] > best).astype(int)
        r['length threshold'] = ((yp == y[te]).mean() * 100, balanced_accuracy_score(y[te], yp) * 100)
        r['majority'] = ((y[te] == 0).mean() * 100, 50.0)
        rows.append(r)
    return rows


def report(rows):
    print(f"{'variant':<22}{'accuracy':>10}{'balanced':>10}   per fold (accuracy)")
    for name in ('with duration', 'duration removed', 'duration alone', 'length threshold', 'majority'):
        a = np.array([r[name][0] for r in rows]); b = np.array([r[name][1] for r in rows])
        print(f"{name:<22}{a.mean():>10.2f}{b.mean():>10.2f}   " + ' '.join(f'{v:.2f}' for v in a))
    print('operating points:', ' '.join(f"{r['thr']:.2f}" for r in rows))
    if 'maxdiff' in rows[0]:
        print('largest difference from the stored random-forest scores:',
              f"{max(r['maxdiff'] for r in rows):.6f}", '(0 means the stored run is reproduced exactly)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--pred', default='v3/v3_correct')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    import irds_data as Dm
    samples = Dm.index_dataset(a.data)
    X, yg, yc, subject, meta, duration = Dm.load_matrix(samples, T_out=64, verbose=False)
    keep = np.array([m.correct in (1, 2) for m in meta])
    y, X, subject, duration = yc[keep], X[keep], subject[keep], duration[keep]
    print(f'N={len(y)} classes={np.bincount(y).tolist()} subjects={len(np.unique(subject))}\n')
    report(replay(X, y, subject, duration, Path(a.pred), a.seed))
