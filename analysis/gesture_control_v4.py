"""Compute-matched random escalation control on the gesture task.

Section 7 claims confidence-based escalation yields nothing over a control that
spends the same computation on randomly chosen samples, on either task. The
correctness-task control is in extra_v4.py; this is the gesture-task one.

Writes gesture_escalation_v4.json.
"""
import json

import numpy as np
from sklearn.metrics import balanced_accuracy_score

G = 'v4/v4_gesture'
CHEAP = ['cnn_only', 'random_forest', 'svm_rbf']
FULL5 = ['cnn_only', 'lstm_central', 'stgcn', 'random_forest', 'svm_rbf']
RATE = 0.30
SEED = 20261005


def conf_avg(ps):
    P = np.stack(ps, 0)
    W = P.max(2)
    W = W / W.sum(0, keepdims=True)
    return np.einsum('mn,mnk->nk', W, P)


y, S = [], {m: [] for m in FULL5}
for k in range(5):
    y.append(np.load(f'{G}/predictions/svm_rbf/fold{k}.npz')['y_true'])
    for m in FULL5:
        S[m].append(np.load(f'{G}/predictions/{m}/fold{k}.npz')['y_score'])
y = np.concatenate(y)
S = {m: np.concatenate(v) for m, v in S.items()}

Pc, Pf = conf_avg([S[m] for m in CHEAP]), conf_avg([S[m] for m in FULL5])
yc, yf = Pc.argmax(1), Pf.argmax(1)
conf = Pc.max(1)
k = int(round(len(y) * RATE))
rng = np.random.default_rng(SEED)


def mix(idx):
    """Accuracy when `idx` is answered by the full bank and the rest cheaply."""
    yp = yc.copy()
    yp[idx] = yf[idx]
    return (y == yp).mean() * 100, balanced_accuracy_score(y, yp) * 100


base_cheap = (y == yc).mean() * 100
base_full = (y == yf).mean() * 100
conf_acc, conf_bal = mix(np.argsort(conf)[:k])            # least confident k
rand = np.array([mix(rng.choice(len(y), k, replace=False))[0] for _ in range(200)])

print(f'{len(y)} gesture predictions over 5 folds, single seed')
print(f'  cheap path only              {base_cheap:6.2f}%')
print(f'  full bank only               {base_full:6.2f}%')
print(f'  escalate {RATE:.0%} by confidence   {conf_acc:6.2f}%  '
      f'(balanced {conf_bal:.2f}%)')
print(f'  escalate {RATE:.0%} at random       {rand.mean():6.2f}%  '
      f'[{np.percentile(rand, 2.5):.2f}, {np.percentile(rand, 97.5):.2f}]')

json.dump(dict(rate=RATE, n=int(len(y)), cheap=base_cheap, full=base_full,
               confidence=conf_acc, conf_bal=conf_bal,
               random_mean=float(rand.mean()),
               random_lo=float(np.percentile(rand, 2.5)),
               random_hi=float(np.percentile(rand, 97.5))),
          open('gesture_escalation_v4.json', 'w'), indent=1, default=float)
print('\nwritten gesture_escalation_v4.json')
