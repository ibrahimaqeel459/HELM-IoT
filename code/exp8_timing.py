#!/usr/bin/env python3
"""
exp8_timing.py — end-to-end per-sample cost.

Times every component of the pipeline on the evaluation host under one
protocol (batch size one, 200 timed passes after 20 warm-up passes): the three
neural branches, the random forest, the SVM, the per-joint feature extraction
the two shallow learners share, and the Level-2 fusion head.

Latency does not depend on trained weights, so this script does not need the
trained models: it builds the same architectures and fits the shallow learners
on a subset, which is enough for a realistic predict-time measurement.

    python exp8_timing.py --data <path>/SkeletonData/RawData

Writes timing.json next to itself and prints the table for the paper.
"""
import argparse, json, platform, time
import numpy as np
import torch

import irds_data as D
import models as M

N_WARM, N_TIMED = 20, 200


def time_it(fn, n_warm=N_WARM, n_timed=N_TIMED):
    """Median is the headline: it is what the original cost_proxies used, and it
    is far less exposed to scheduler noise than the mean on a desktop."""
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.asarray(ts)
    return {'median_ms': float(np.median(ts)), 'mean_ms': float(ts.mean()),
            'sd_ms': float(ts.std(ddof=1)), 'p95_ms': float(np.percentile(ts, 95)),
            'iqr_ms': float(np.percentile(ts, 75) - np.percentile(ts, 25))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--task', default='correct', choices=['correct', 'gesture'])
    ap.add_argument('--fit-n', type=int, default=1700,
                    help='rows used to fit RF/SVM so predict time is realistic')
    a = ap.parse_args()

    torch.set_num_threads(1)          # batch-size-one edge inference, not throughput

    samples = D.index_dataset(a.data)
    X, yg, yc, subject, meta, duration = D.load_matrix(samples, T_out=64, verbose=False)
    keep = np.array([m.correct in (1, 2) for m in meta])
    X, duration = X[keep], duration[keep]
    y = (yg if a.task == 'gesture' else yc)[keep]
    n_cls = int(y.max()) + 1
    Xm = M.to_multistream(X)
    print(f'[data] {len(X)} recordings, {n_cls} classes')

    nets = {'cnn': M.TemporalCNN(n_cls).eval(),
            'lstm': M.LSTMNet(n_cls).eval(),
            'stgcn': M.STGCN(n_cls, in_ch=9).eval()}
    x1 = torch.as_tensor(X[:1])
    m1 = torch.as_tensor(Xm[:1])

    res = {}
    with torch.no_grad():
        res['cnn'] = time_it(lambda: nets['cnn'](x1))
        res['lstm'] = time_it(lambda: nets['lstm'](x1))
        res['stgcn'] = time_it(lambda: nets['stgcn'](m1))

    # the three components the paper currently counts as zero
    res['features'] = time_it(lambda: M.rf_features(X[:1], duration[:1]))

    fit = slice(0, min(a.fit_n, len(X)))
    F = M.rf_features(X[fit], duration[fit])
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=1,
                                class_weight='balanced', random_state=0).fit(F, y[fit])
    svm = M.make_svm(0).fit(F, y[fit])
    f1 = F[:1]
    res['random_forest'] = time_it(lambda: rf.predict_proba(f1))
    res['svm'] = time_it(lambda: svm.predict_proba(f1))

    n_learners = 5
    L = torch.randn(1, n_learners, n_cls)
    e = torch.ones(1, 1)                  # (B, 1) -- gate_mask squeezes the last dim
    avg = M.AverageFusion(n_cls, n_learners).eval()
    gat = M.GraphAttentionFusion(n_cls, n_learners).eval()
    mask = M.gate_mask(e, n_learners, [1, 3])
    with torch.no_grad():
        res['fusion_average'] = time_it(lambda: avg(L, mask, e))
        res['fusion_graph'] = time_it(lambda: gat(L, mask, e))

    # ---- batch sweep: separates fixed per-call overhead from real computation
    print('\n[batch sweep] shallow learners, median ms per call')
    sweep = {}
    for b in (1, 8, 32, 128):
        if b > len(F):
            continue
        xb = F[:b]
        sweep[b] = {
            'random_forest': time_it(lambda: rf.predict_proba(xb), 5, 40)['median_ms'],
            'svm': time_it(lambda: svm.predict_proba(xb), 5, 40)['median_ms'],
            'features': time_it(lambda: M.rf_features(X[:b], duration[:b]), 5, 40)['median_ms'],
        }
        print(f'  batch {b:4d}: ' + '  '.join(
            f'{k} {v:8.3f} ({v/b:7.4f}/sample)' for k, v in sweep[b].items()))

    ms = {k: v['median_ms'] for k, v in res.items()}
    shared = ms['features'] + ms['random_forest'] + ms['svm'] + ms['fusion_average']
    cheap_neural = ms['cnn']
    full_neural = ms['cnn'] + ms['lstm'] + ms['stgcn']
    cheap_e2e = cheap_neural + shared
    full_e2e = full_neural + shared

    out = {
        'host': {'platform': platform.platform(), 'processor': platform.processor(),
                 'torch': torch.__version__, 'threads': 1, 'batch_size': 1,
                 'protocol': f'{N_WARM} warm-up, {N_TIMED} timed passes'},
        'ms_per_sample': ms, 'detail': res, 'batch_sweep': sweep,
        'derived': {
            'shared_ms': shared,
            'cheap_neural_ms': cheap_neural, 'full_neural_ms': full_neural,
            'cheap_end_to_end_ms': cheap_e2e, 'full_end_to_end_ms': full_e2e,
            'reduction_neural_pct': 100 * (1 - cheap_neural / full_neural),
            'reduction_end_to_end_pct': 100 * (1 - cheap_e2e / full_e2e),
        },
    }
    if 32 in sweep:
        sh32 = sum(v / 32 for v in sweep[32].values()) + ms['fusion_average']
        out['derived']['shared_ms_batch32'] = sh32
        out['derived']['cheap_end_to_end_ms_batch32'] = cheap_neural + sh32
        out['derived']['full_end_to_end_ms_batch32'] = full_neural + sh32
        out['derived']['reduction_end_to_end_pct_batch32'] = 100 * (
            1 - (cheap_neural + sh32) / (full_neural + sh32))
    with open('timing.json', 'w') as f:
        json.dump(out, f, indent=2)

    print(f'\n{"component":18s} {"median":>9s} {"mean":>9s} {"IQR":>8s}')
    for k, v in res.items():
        print(f'{k:18s} {v["median_ms"]:9.4f} {v["mean_ms"]:9.4f} {v["iqr_ms"]:8.4f}')
    d = out['derived']
    print(f'\nshared on every sample (features + RF + SVM + fusion): {d["shared_ms"]:.4f} ms')
    print(f'  gated path  end-to-end : {d["cheap_end_to_end_ms"]:.4f} ms')
    print(f'  full path   end-to-end : {d["full_end_to_end_ms"]:.4f} ms')
    print(f'  reduction, neural only : {d["reduction_neural_pct"]:.1f}%   (paper reports 90.0%)')
    print(f'  reduction, END-TO-END  : {d["reduction_end_to_end_pct"]:.1f}%   (batch size 1)')
    if 'reduction_end_to_end_pct_batch32' in d:
        print(f'  reduction, END-TO-END  : {d["reduction_end_to_end_pct_batch32"]:.1f}%   '
              f'(shallow learners batched 32; shared cost {d["shared_ms_batch32"]:.3f} ms)')
    print('\nRead the batch sweep before quoting the batch-1 figure: if random_forest\n'
          'barely grows from batch 1 to batch 32, its cost is per-call framework\n'
          'overhead rather than computation, and the batch-1 end-to-end number is a\n'
          'property of the implementation rather than of the method.')
    print('\nwrote timing.json')


if __name__ == '__main__':
    main()
