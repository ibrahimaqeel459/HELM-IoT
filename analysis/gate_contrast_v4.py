"""The energy-gate contrast, taken within each fusion head.

The gate removes the LSTM and the ST-GCN. Its effect must therefore be measured
between two configurations that differ only in that, which means holding the
Level-2 head fixed: a gated graph-attention configuration against an ungated
graph-attention one, and likewise for confidence-weighted averaging. Comparing
across heads mixes the gate's effect with the choice of head and is not a gate
contrast. Reproduces every figure quoted in Sections 6.3, 7 and 8.
"""
import numpy as np
from scipy import stats

CORRECT = ['v4/v4_correct', 'v4/v4_correct_s1', 'v4/v4_correct_s2',
           'v4/v4_correct_s3']
GESTURE = ['v4/v4_gesture']
CHEAP = ['cnn_only', 'random_forest', 'svm_rbf']
FULL5 = ['cnn_only', 'lstm_central', 'stgcn', 'random_forest', 'svm_rbf']


def conf_avg(ps):
    P = np.stack(ps, 0)
    W = P.max(2)
    W = W / W.sum(0, keepdims=True)
    return np.einsum('mn,mnk->nk', W, P)


def contrasts(roots):
    """Per-fold (graph-head, averaging-head) gate differences, and per seed."""
    graph, avg, per_seed = [], [], []
    for r in roots:
        seed = []
        for k in range(5):
            lp = np.load(f'{r}/predictions_lowpower/fold{k}.npz')   # gated, graph
            hm = np.load(f'{r}/predictions/helm/fold{k}.npz')       # ungated, graph
            y = lp['y_true']
            d = (lp['y_pred'] == y).mean() * 100 - (hm['y_pred'] == y).mean() * 100
            graph.append(d)
            seed.append(d)
            S = {m: np.load(f'{r}/predictions/{m}/fold{k}.npz')['y_score']
                 for m in FULL5}
            pc = conf_avg([S[m] for m in CHEAP]).argmax(1)
            pf = conf_avg([S[m] for m in FULL5]).argmax(1)
            avg.append((pc == y).mean() * 100 - (pf == y).mean() * 100)
        per_seed.append(float(np.mean(seed)))
    return np.array(graph), np.array(avg), per_seed


def report(label, d):
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    p = stats.ttest_1samp(d, 0).pvalue
    print(f'  {label:<34} {d.mean():+6.2f}  95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]  '
          f'p = {p:.4f}  (n = {len(d)})')


for task, roots in (('CORRECTNESS', CORRECT), ('GESTURE', GESTURE)):
    g, a, seeds = contrasts(roots)
    print(f'\n{task}: accuracy change from closing the gate')
    report('graph-attention head', g)
    report('confidence-weighted head', a)
    if len(seeds) > 1:
        print('  per seed, graph head:',
              ', '.join(f'{v:+.2f}' for v in seeds))
