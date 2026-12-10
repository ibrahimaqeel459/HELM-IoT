"""Table 12: learner subsets under leave-one-fold-out weighting, five learners.

Reimplements the archive's analysis with its own method (softmax weights over
log-probabilities, fitted on the other nineteen folds and applied to the held-out
one), but with all five learners, the v4 predictions and the measured latencies.
"""
import itertools
import os
os.makedirs('out/figs', exist_ok=True)   # all outputs go to ./out
import json

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

ROOTS = ['v4/v4_correct', 'v4/v4_correct_s1', 'v4/v4_correct_s2', 'v4/v4_correct_s3']
LEARNERS = ['cnn_only', 'lstm_central', 'stgcn', 'random_forest', 'svm_rbf']
SHORT = {'cnn_only': 'CNN', 'lstm_central': 'LSTM', 'stgcn': 'ST-GCN',
         'random_forest': 'RF', 'svm_rbf': 'SVM'}
# measured neural cost per sample, batch 1 (timing.json); the shallow learners
# carry no neural cost
MS = {'cnn_only': 0.29995, 'lstm_central': 0.52950, 'stgcn': 3.04745,
      'random_forest': 0.0, 'svm_rbf': 0.0}


def load():
    folds = []
    for r in ROOTS:
        for k in range(5):
            y = np.load(f'{r}/predictions/svm_rbf/fold{k}.npz')['y_true']
            P = {m: np.load(f'{r}/predictions/{m}/fold{k}.npz')['y_score']
                 for m in LEARNERS}
            folds.append((y, P))
    return folds


FOLDS = load()
TH = []
for r in ROOTS:
    TH += json.load(open(f'{r}/thresholds.json'))
assert len(TH) == len(FOLDS), (len(TH), len(FOLDS))


def learned_w(P_tr, y_tr):
    L = np.log(np.clip(P_tr, 1e-9, 1))
    m = L.shape[0]

    def nll(w):
        a = np.exp(w - w.max()); a = a / a.sum()
        z = np.einsum('m,mnk->nk', a, L)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p = p / p.sum(1, keepdims=True)
        return -np.log(np.clip(p[np.arange(len(y_tr)), y_tr], 1e-12, 1)).mean()

    r = minimize(nll, np.zeros(m), method='Nelder-Mead',
                 options={'maxiter': 2000, 'xatol': 1e-4, 'fatol': 1e-6})
    a = np.exp(r.x - r.x.max())
    return a / a.sum()


def apply_w(P, a):
    L = np.log(np.clip(P, 1e-9, 1))
    z = np.einsum('m,mnk->nk', a, L)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def evaluate(sub):
    acc, bal = [], []
    for i, (y, P) in enumerate(FOLDS):
        # weights fitted on every other fold, applied to this one
        Ptr = np.concatenate(
            [np.stack([FOLDS[j][1][m] for m in sub], 0) for j in range(len(FOLDS))
             if j != i], axis=1)
        ytr = np.concatenate([FOLDS[j][0] for j in range(len(FOLDS)) if j != i])
        a = learned_w(Ptr, ytr)
        p = apply_w(np.stack([P[m] for m in sub], 0), a)
        yp = (p[:, 1] >= TH[i]).astype(int)
        acc.append((y == yp).mean() * 100)
        bal.append(balanced_accuracy_score(y, yp) * 100)
    return np.mean(acc), np.std(acc, ddof=1), np.mean(bal)


WANT = [('LSTM + SVM', ('lstm_central', 'svm_rbf')),
        ('LSTM + RF + SVM', ('lstm_central', 'random_forest', 'svm_rbf')),
        ('CNN + LSTM + RF + SVM',
         ('cnn_only', 'lstm_central', 'random_forest', 'svm_rbf')),
        ('All five learners', tuple(LEARNERS)),
        ('CNN + RF + SVM (gated path)', ('cnn_only', 'random_forest', 'svm_rbf')),
        ('Without the SVM (four learners)',
         ('cnn_only', 'lstm_central', 'stgcn', 'random_forest')),
        ('CNN + RF', ('cnn_only', 'random_forest'))]

rows = []
for lbl, sub in WANT:
    a, sd, bal = evaluate(sub)
    cost = sum(MS[m] for m in sub)
    rows.append(dict(label=lbl, acc=a, sd=sd, bal=bal, cost=cost))
    print(f'{lbl:<34}{cost:>5.2f} ms  {a:>6.2f}±{sd:<5.2f}  bal {bal:>6.2f}',
          flush=True)

rows.sort(key=lambda r: -r['acc'])
print('\nsorted by accuracy:')
for r in rows:
    print(f"  {r['label']:<34}{r['cost']:>5.2f}  {r['acc']:>6.2f}±{r['sd']:<5.2f}"
          f"  {r['bal']:>6.2f}")
json.dump(rows, open('out/subsets_v4.json', 'w'), indent=1,
          default=float)
print('\nwritten subsets_v4.json')
