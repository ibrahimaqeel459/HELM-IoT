"""Session simulation under discharge (Table 10, Figure 6).

A device starts at full charge, each inference draws its own cost from the
budget, and the gate fires when the residual-energy state crosses the
threshold. The cheap path is CNN + RF + SVM and the full path is the
five-learner bank; costs are the measured batched end-to-end figures from
timing.json.
"""
import json
import os
os.makedirs('out/figs', exist_ok=True)   # all outputs go to ./out

import numpy as np

ROOTS = ['v4/v4_correct', 'v4/v4_correct_s1', 'v4/v4_correct_s2', 'v4/v4_correct_s3']
CHEAP = ['cnn_only', 'random_forest', 'svm_rbf']
FULL = ['cnn_only', 'lstm_central', 'stgcn', 'random_forest', 'svm_rbf']

# measured, batch 32, from timing.json "derived"
C_CHEAP = 1.163007812792216
C_FULL = 4.739957812361695
CAP = 5000.0            # ms-equivalent capacity, as in the released simulation
EPS = 0.35
ORDERS = 20


def conf_avg(ps):
    P = np.stack(ps, 0)
    W = P.max(2)
    W = W / W.sum(0, keepdims=True)
    return np.einsum('mn,mnk->nk', W, P)


y, thr, scores = [], [], {m: [] for m in FULL}
for r in ROOTS:
    th = json.load(open(f'{r}/thresholds.json'))
    for k in range(5):
        ref = np.load(f'{r}/predictions/svm_rbf/fold{k}.npz')
        y.append(ref['y_true'])
        thr.append(np.full(len(ref['y_true']), th[k], float))
        for m in FULL:
            scores[m].append(np.load(f'{r}/predictions/{m}/fold{k}.npz')['y_score'])
y = np.concatenate(y)
thr = np.concatenate(thr)
S = {m: np.concatenate(scores[m]) for m in FULL}

Pc = conf_avg([S[m] for m in CHEAP])
Pf = conf_avg([S[m] for m in FULL])
okc = ((Pc[:, 1] >= thr).astype(int) == y)
okf = ((Pf[:, 1] >= thr).astype(int) == y)
conf = Pc.max(1)
N = len(y) // len(ROOTS)          # one session is one pass over the corpus

print(f'records pooled {len(y)}  one session = {N} assessments')
print(f'cheap path accuracy {okc.mean()*100:.2f}%  full path {okf.mean()*100:.2f}%')
print(f'costs: cheap {C_CHEAP:.3f} ms, full {C_FULL:.3f} ms (batched end-to-end)\n')


def simulate(policy, tau=None):
    done, corr = [], []
    for s in range(ORDERS):
        rng = np.random.default_rng(1000 + s)
        order = rng.permutation(len(y))[:N]
        e, d, c = CAP, 0, 0
        for i in order:
            frac = e / CAP
            if policy == 'static_full':
                uf = True
            elif policy == 'static_cheap':
                uf = False
            elif policy == 'gate_only':
                uf = frac >= EPS
            else:
                uf = (frac >= EPS) and (conf[i] < tau)
            cost = C_FULL if uf else C_CHEAP
            if e < cost:
                break
            e -= cost
            c += int(okf[i] if uf else okc[i])
            d += 1
        done.append(d)
        corr.append(c)
    return (float(np.mean(done)), 100 * sum(corr) / max(sum(done), 1),
            float(np.mean(corr)))


POLICIES = [('Static full ensemble', 'static_full', None),
            ('Energy-gated', 'gate_only', None),
            ('Gate + escalation (τ = 0.7)', 'gate_escalate', 0.7),
            ('Gate + escalation (τ = 0.9)', 'gate_escalate', 0.9)]

rows = []
print(f"{'Policy':<30}{'Completed':>12}{'Session acc (%)':>18}{'Correct':>10}")
for lbl, pol, tau in POLICIES:
    d, a, c = simulate(pol, tau)
    rows.append(dict(label=lbl, done=d, acc=a, correct=c))
    print(f'{lbl:<30}{d:>8.0f} of {N}{a:>14.2f}{c:>12.0f}')

json.dump(dict(rows=rows, N=N, cap=CAP, eps=EPS,
               c_cheap=C_CHEAP, c_full=C_FULL),
          open('out/session_v4.json', 'w'), indent=1, default=float)
print('\nwritten session_v4.json')
