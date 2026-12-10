"""Everything else the manuscript quotes, recomputed from the v4 predictions."""
import json
import os
os.makedirs('out/figs', exist_ok=True)   # all outputs go to ./out

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

V4 = ['v4/v4_correct', 'v4/v4_correct_s1', 'v4/v4_correct_s2', 'v4/v4_correct_s3']
LEARNERS = ['cnn_only', 'lstm_central', 'random_forest', 'stgcn', 'svm_rbf']
out = {}


def load(roots, m):
    rows = []
    for r in roots:
        for k in range(5):
            p = (f'{r}/predictions_lowpower/fold{k}.npz' if m == 'gated'
                 else f'{r}/predictions/{m}/fold{k}.npz')
            d = np.load(p)
            ref = np.load(f'{r}/predictions/svm_rbf/fold{k}.npz')
            rows.append((d['y_true'], d['y_pred'], d['y_score'],
                         ref['subject'], ref['duration']))
    return rows


def pool(roots, m):
    rs = load(roots, m)
    return (np.concatenate([r[0] for r in rs]),
            np.concatenate([r[1] for r in rs]),
            np.concatenate([r[2][:, 1] for r in rs]),
            np.concatenate([r[3] for r in rs]),
            np.concatenate([r[4] for r in rs]))


# ---------------------------------------------------- Figure 3: confusion
print('=== Figure 3: energy-gated confusion, pooled over 20 folds ===')
yt, yp, _, _, _ = pool(V4, 'gated')
cm = confusion_matrix(yt, yp)
n1 = int((yt == 1).sum())
miss = int(((yt == 1) & (yp != 1)).sum())
rec1 = (yp[yt == 1] == 1).mean() * 100
rec0 = (yp[yt == 0] == 0).mean() * 100
flagged = int(((yt == 0) & (yp == 1)).sum())
print(cm)
print(f'recovers {rec1:.1f}% of incorrect executions, missing {miss} of {n1}')
print(f'accepts {rec0:.1f}% of correct ones; {flagged} correct executions flagged')
print(f'corpus is {(yt == 0).mean() * 100:.1f}% correct')
out['fig3'] = dict(rec1=rec1, miss=miss, n1=n1, rec0=rec0, flagged=flagged,
                   pct_correct=(yt == 0).mean() * 100, cm=cm.tolist())

# ---------------------------------------------------- Figure 4: pooled AUC
print('\n=== Figure 4: pooled ROC-AUC ===')
out['fig4'] = {}
for m in ('non_graph_ensemble', 'svm_rbf', 'helm', 'gated'):
    yt, _, ys, _, _ = pool(V4, m)
    a = roc_auc_score(yt, ys)
    out['fig4'][m] = a
    print(f'  {m:<22}{a:.3f}')

# ---------------------------------------------------- Table 11: cohorts
print('\n=== Table 11: by participant group ===')
yt, yp, _, su, _ = pool(V4, 'gated')
blocks = {'1xx (control)': lambda s: (s >= 100) & (s < 200),
          '2xx (patient)': lambda s: (s >= 200) & (s < 300),
          '3xx (control)': lambda s: (s >= 300) & (s < 400)}
out['t11'] = {}
for lbl, f in blocks.items():
    k = f(su)
    if not k.any():
        continue
    nsub = len(np.unique(su[k]))
    inc = (yt[k] == 1).mean() * 100
    acc = (yt[k] == yp[k]).mean() * 100
    bal = (balanced_accuracy_score(yt[k], yp[k]) * 100
           if len(np.unique(yt[k])) == 2 else float('nan'))
    out['t11'][lbl] = dict(n_sub=nsub, n=int(k.sum()), inc=inc, acc=acc, bal=bal)
    print(f'  {lbl:<16}subjects {nsub:>3}  records {k.sum():>5}  '
          f'incorrect {inc:>5.1f}%  acc {acc:>6.2f}  bal {bal:>6.2f}')
print(f'  all subject ids: {sorted(np.unique(su).tolist())}')

# Tables 10 and 12 are produced by session_v4.py and subsets_v4.py.

json.dump(out, open('out/derived_v4.json', 'w'), indent=1, default=float)
print('\nwritten derived_v4.json')
