"""Calibration of the cheap path, the compute-matched escalation control, and
the extra learner subsets the Section 6.6 prose quotes."""
import json
import os
os.makedirs('out/figs', exist_ok=True)   # all outputs go to ./out

import numpy as np
from sklearn.metrics import balanced_accuracy_score

C = ['v4/v4_correct', 'v4/v4_correct_s1', 'v4/v4_correct_s2', 'v4/v4_correct_s3']
G = ['v4/v4_gesture']
CHEAP = ['cnn_only', 'random_forest', 'svm_rbf']
FULL5 = ['cnn_only', 'lstm_central', 'stgcn', 'random_forest', 'svm_rbf']
out = {}


def conf_avg(ps):
    P = np.stack(ps, 0)
    W = P.max(2)
    W = W / W.sum(0, keepdims=True)
    return np.einsum('mn,mnk->nk', W, P)


def gather(roots):
    y, thr, S = [], [], {m: [] for m in FULL5}
    for r in roots:
        try:
            th = json.load(open(f'{r}/thresholds.json'))
        except FileNotFoundError:
            th = None
        for k in range(5):
            ref = np.load(f'{r}/predictions/svm_rbf/fold{k}.npz')
            y.append(ref['y_true'])
            n = len(ref['y_true'])
            thr.append(np.full(n, th[k] if th else np.nan, float))
            for m in FULL5:
                S[m].append(np.load(f'{r}/predictions/{m}/fold{k}.npz')['y_score'])
    return (np.concatenate(y), np.concatenate(thr),
            {m: np.concatenate(S[m]) for m in FULL5})


def ece(conf, correct, bins=15):
    e, n = 0.0, len(conf)
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return e * 100


def aurc(conf, correct):
    """Area under the risk-coverage curve, as a percentage."""
    o = np.argsort(-conf)
    err = (~correct[o]).astype(float)
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    return risk.mean() * 100


print('=== calibration of the cheap path ===')
out['cal'] = {}
for lbl, roots in (('correctness', C), ('gesture', G)):
    y, thr, S = gather(roots)
    Pc = conf_avg([S[m] for m in CHEAP])
    if lbl == 'correctness':
        yp = (Pc[:, 1] >= thr).astype(int)
    else:
        yp = Pc.argmax(1)
    conf = Pc.max(1)
    ok = (yp == y)
    e, a = ece(conf, ok), aurc(conf, ok)
    out['cal'][lbl] = dict(ece=e, aurc=a, acc=ok.mean() * 100)
    print(f'  {lbl:<12}ECE {e:5.2f}%   AURC {a:5.2f}%   cheap-path acc {ok.mean()*100:6.2f}%')

print('\n=== escalation at a fixed 30% rate against a compute-matched random control ===')
y, thr, S = gather(C)
Pc = conf_avg([S[m] for m in CHEAP])
Pf = conf_avg([S[m] for m in FULL5])
yc = (Pc[:, 1] >= thr).astype(int)
yf = (Pf[:, 1] >= thr).astype(int)
conf = Pc.max(1)
RATE = 0.30
k = int(round(len(y) * RATE))
sel_conf = np.argsort(conf)[:k]                 # least confident
rng = np.random.default_rng(20261004)
base_cheap = (y == yc).mean() * 100
base_full = (y == yf).mean() * 100


def mix(idx):
    yp = yc.copy()
    yp[idx] = yf[idx]
    return (y == yp).mean() * 100, balanced_accuracy_score(y, yp) * 100


conf_acc, conf_bal = mix(sel_conf)
rand = np.array([mix(rng.choice(len(y), k, replace=False))[0] for _ in range(200)])
out['escalate'] = dict(rate=RATE, cheap=base_cheap, full=base_full,
                       confidence=conf_acc, conf_bal=conf_bal,
                       random_mean=float(rand.mean()),
                       random_lo=float(np.percentile(rand, 2.5)),
                       random_hi=float(np.percentile(rand, 97.5)))
print(f'  cheap path only              {base_cheap:6.2f}%')
print(f'  full bank only               {base_full:6.2f}%')
print(f'  escalate 30% by confidence   {conf_acc:6.2f}%  (balanced {conf_bal:.2f}%)')
print(f'  escalate 30% at random       {rand.mean():6.2f}%  '
      f'[{np.percentile(rand, 2.5):.2f}, {np.percentile(rand, 97.5):.2f}]')

print('\n=== extra learner subsets quoted in Section 6.6 ===')
MS = {'cnn_only': 0.29995, 'lstm_central': 0.52950, 'stgcn': 3.04745,
      'random_forest': 0.0, 'svm_rbf': 0.0}
out['subsets'] = {}
for lbl, roots, sub in (('correctness CNN+RF', C, ['cnn_only', 'random_forest']),
                        ('correctness LSTM+RF', C, ['lstm_central', 'random_forest']),
                        ('gesture CNN+RF', G, ['cnn_only', 'random_forest']),
                        ('gesture all five', G, FULL5),
                        ('correctness all five', C, FULL5)):
    y2, thr2, S2 = gather(roots)
    P = conf_avg([S2[m] for m in sub])
    yp = (P[:, 1] >= thr2).astype(int) if roots is C else P.argmax(1)
    acc = (y2 == yp).mean() * 100
    cost = sum(MS[m] for m in sub)
    out['subsets'][lbl] = dict(acc=acc, cost=cost)
    print(f'  {lbl:<24}{cost:>5.2f} ms  {acc:6.2f}%')

json.dump(out, open('out/extra_v4.json', 'w'), indent=1, default=float)
print('\nwritten extra_v4.json')
