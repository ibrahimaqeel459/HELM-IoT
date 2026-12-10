"""Twenty-fold statistics for the correctness task, and the gesture contrasts.

v4 holds the runs reported in the paper (descriptors with eight DCT terms); v3
holds the same runs with the descriptor set without those terms. Seeds match,
so folds and held-out participants are identical and every comparison is
paired. One fixed bootstrap seed is used throughout.
"""
import glob
import os
os.makedirs('out/figs', exist_ok=True)   # all outputs go to ./out
import json
import os
import warnings

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings('ignore')

V3 = ['v3/v3_correct', 'v3/v3_correct_s1', 'v3/v3_correct_s2', 'v3/v3_correct_s3']
V4 = ['v4/v4_correct', 'v4/v4_correct_s1', 'v4/v4_correct_s2', 'v4/v4_correct_s3']
NAMES = {'svm_rbf': 'SVM (RBF kernel)',
         'non_graph_ensemble': 'HELM (confidence-weighted fusion)',
         'random_forest': 'Random forest',
         'stgcn': 'ST-GCN (multi-stream)',
         'gated': 'HELM, energy-gated',
         'helm': 'HELM (graph-attention fusion)',
         'lstm_central': 'LSTM (centralised)',
         'cnn_only': 'CNN-only'}
ORDER = ['svm_rbf', 'non_graph_ensemble', 'random_forest', 'stgcn',
         'gated', 'helm', 'lstm_central', 'cnn_only']
BOOT = 20000
SEED = 20261004


def folds(roots, m):
    out = []
    for r in roots:
        for k in range(5):
            p = (f'{r}/predictions_lowpower/fold{k}.npz' if m == 'gated'
                 else f'{r}/predictions/{m}/fold{k}.npz')
            d = np.load(p)
            sub = np.load(f'{r}/predictions/svm_rbf/fold{k}.npz')['subject']
            out.append((d['y_true'], d['y_pred'], d['y_score'][:, 1], sub))
    return out


def summarise(roots, m):
    a, b, u, r1 = [], [], [], []
    for yt, yp, ys, _ in folds(roots, m):
        a.append((yt == yp).mean() * 100)
        b.append(balanced_accuracy_score(yt, yp) * 100)
        u.append(roc_auc_score(yt, ys))
        r1.append((yp[yt == 1] == 1).mean() * 100)
    f = lambda v: (np.mean(v), np.std(v, ddof=1))
    return dict(acc=f(a), bal=f(b), auc=f(u), rec1=f(r1), n=len(a))


def _compare(recs, metric):
    """Paired difference with a participant-clustered bootstrap and a fold-level t-test.

    The bootstrap draws participants with replacement and keeps the multiplicity
    of every draw: a participant drawn twice contributes all of their recordings
    twice. (Selecting recordings with np.isin would count such a participant once
    and understate every interval.)
    """
    rng = np.random.default_rng(SEED)
    subs = np.unique(np.concatenate([r[3] for r in recs]))
    YT = np.concatenate([r[0] for r in recs])
    P = np.concatenate([r[1] for r in recs])
    Q = np.concatenate([r[2] for r in recs])
    si = np.searchsorted(subs, np.concatenate([r[3] for r in recs]))
    ncls = int(YT.max()) + 1
    N = np.zeros((len(subs), ncls)); CP = N.copy(); CQ = N.copy()
    np.add.at(N, (si, YT), 1)
    np.add.at(CP, (si, YT), P == YT)
    np.add.at(CQ, (si, YT), Q == YT)

    def stat(w):
        n = w @ N; cp = w @ CP; cq = w @ CQ
        if metric == 'acc':
            return (cp.sum() - cq.sum()) / n.sum() * 100
        ok = n > 0
        return ((cp[ok] / n[ok]).mean() - (cq[ok] / n[ok]).mean()) * 100

    pt = stat(np.ones(len(subs)))
    dr = np.array([stat(np.bincount(rng.integers(0, len(subs), len(subs)),
                                    minlength=len(subs)).astype(float))
                   for _ in range(BOOT)])
    lo, hi = np.percentile(dr, [2.5, 97.5])
    p = min(2 * min((dr <= 0).mean(), (dr >= 0).mean()), 1.0)
    if metric == 'acc':
        d = np.array([((yt == pa).mean() - (yt == pb).mean()) * 100
                      for yt, pa, pb, _ in recs])
    else:
        d = np.array([(balanced_accuracy_score(yt, pa)
                       - balanced_accuracy_score(yt, pb)) * 100
                      for yt, pa, pb, _ in recs])
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    return dict(point=pt, lo=lo, hi=hi, p=p, fold=d.mean(),
                flo=ci[0], fhi=ci[1], fp=stats.ttest_1samp(d, 0).pvalue)


def paired(m, metric, A=V4, B=V3):
    """Model m under version A minus the same model under version B."""
    fa, fb = folds(A, m), folds(B, m)
    return _compare([(yt, pa, pb, su)
                     for (yt, pa, _, su), (_, pb, _, _) in zip(fa, fb)], metric)


def between(a, b, metric, roots=V4):
    """Model a minus model b within one version."""
    fa, fb = folds(roots, a), folds(roots, b)
    return _compare([(yt, pa, pb, su)
                     for (yt, pa, _, su), (_, pb, _, _) in zip(fa, fb)], metric)


if __name__ == '__main__':
    # fold identity check
    bad = 0
    for m in ('svm_rbf',):
        for (yt3, _, _, s3), (yt4, _, _, s4) in zip(folds(V3, m), folds(V4, m)):
            if not (np.array_equal(yt3, yt4) and np.array_equal(s3, s4)):
                bad += 1
    print(f'fold identity v3 vs v4: {"OK" if bad == 0 else f"{bad} MISMATCHES"}\n')

    out = {'v3': {}, 'v4': {}, 'delta': {}, 'within_v4': {}}
    print('=== Table 7: correctness, 20 folds ===\n')
    print(f"{'Model':<34}{'Accuracy':>16}{'Balanced':>16}{'AUC':>9}{'Rec(inc)':>10}")
    for m in ORDER:
        s4 = summarise(V4, m)
        s3 = summarise(V3, m)
        out['v4'][m], out['v3'][m] = s4, s3
        print(f'{NAMES[m]:<34}'
              f"{s4['acc'][0]:>9.2f}±{s4['acc'][1]:<5.2f}"
              f"{s4['bal'][0]:>9.2f}±{s4['bal'][1]:<5.2f}"
              f"{s4['auc'][0]:>9.3f}{s4['rec1'][0]:>10.2f}")

    print('\n=== v4 minus v3, paired over the same 20 folds ===\n')
    print(f"{'Model':<34}{'metric':<5}{'bootstrap (95% CI)':>28}{'p':>8}"
          f"{'fold-level (95% CI)':>28}{'p':>8}")
    for m in ORDER:
        for met in ('acc', 'bal'):
            r = paired(m, met)
            out['delta'][f'{m}|{met}'] = r
            print(f'{NAMES[m]:<34}{met:<5}'
                  f"{r['point']:>+11.2f} [{r['lo']:+6.2f},{r['hi']:+6.2f}]{r['p']:>8.3f}"
                  f"{r['fold']:>+11.2f} [{r['flo']:+6.2f},{r['fhi']:+6.2f}]{r['fp']:>8.3f}")

    print('\n=== within v4: key contrasts ===\n')
    # The first two rows are the energy-gate contrast of Table 8: gated against
    # the full ensemble under the same (graph-attention) fusion head.
    pairs = [('gated', 'helm', 'acc'),
             ('gated', 'helm', 'bal'),
             ('gated', 'non_graph_ensemble', 'acc'),
             ('gated', 'non_graph_ensemble', 'bal'),
             ('svm_rbf', 'non_graph_ensemble', 'acc'),
             ('non_graph_ensemble', 'random_forest', 'acc'),
             ('helm', 'non_graph_ensemble', 'acc'),
             ('helm', 'non_graph_ensemble', 'bal'),
             ('helm', 'svm_rbf', 'acc'),
             ('gated', 'svm_rbf', 'bal')]
    for a, b, met in pairs:
        r = between(a, b, met)
        out['within_v4'][f'{a}-{b}|{met}'] = r
        print(f'{a} - {b:<22}{met:<5}'
              f"{r['point']:>+9.2f} [{r['lo']:+6.2f},{r['hi']:+6.2f}] p={r['p']:.4f}"
              f"   fold {r['fold']:>+7.2f} [{r['flo']:+6.2f},{r['fhi']:+6.2f}] "
              f"p={r['fp']:.4f}")

    print('\n=== Table 6: gesture, confidence-weighted ensemble minus each model ===\n')
    out['gesture'] = {}
    for m in ('random_forest', 'gated', 'cnn_only', 'lstm_central', 'helm',
              'svm_rbf', 'stgcn'):
        r = between('non_graph_ensemble', m, 'acc', roots=['v4/v4_gesture'])
        out['gesture'][m] = r
        print(f"{NAMES[m]:<34}{r['point']:>+7.2f} [{r['lo']:+6.2f},{r['hi']:+6.2f}] "
              f"p={r['p']:.4f}")

    print('\n=== per-seed gate effect within the graph-attention head '
          '(gated minus ungated, accuracy) ===')
    for r4, lbl in zip(V4, ['seed 0', 'seed 1', 'seed 2', 'seed 3']):
        g = summarise([r4], 'gated')['acc'][0]
        f = summarise([r4], 'helm')['acc'][0]
        print(f'  {lbl}: {g - f:+.2f}')

    json.dump(out, open('out/v4_stats.json', 'w'),
              indent=1, default=float)
    print('\nwritten v4_stats.json')
