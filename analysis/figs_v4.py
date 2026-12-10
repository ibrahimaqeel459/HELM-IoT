"""Figures 3-6 from the v4 predictions, in the same print style as Figures 1-2.

Liberation Serif (metrically identical to Times New Roman, which the manuscript
sets), the two-colour palette of Figures 1 and 2, and no title inside the image
-- the caption carries it. Series are distinguished by line style and marker as
well as by colour, so the figures survive greyscale printing.
"""
import json
import os
os.makedirs('out/figs', exist_ok=True)   # all outputs go to ./out

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import roc_curve, auc  # noqa: E402

SERIF = 'Liberation Serif'
INK, RULE, MUTE = '#1a1a1a', '#3f3f3f', '#6e6e6e'
ACCENT, WARM, THIRD = '#1f5c8b', '#8c5115', '#4a6b55'
GRID, PALE = '#dcdcdc', '#cfe0ec'

plt.rcParams.update({
    'font.family': SERIF, 'font.size': 8.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': RULE, 'axes.labelcolor': INK, 'axes.linewidth': 0.8,
    'xtick.color': MUTE, 'ytick.color': MUTE, 'xtick.labelsize': 8.2,
    'ytick.labelsize': 8.2, 'text.color': INK,
    'grid.color': GRID, 'grid.linewidth': 0.6,
    'legend.frameon': False, 'figure.dpi': 200, 'savefig.dpi': 600,
})
C = [ACCENT, WARM, THIRD]
LS = ['-', (0, (4, 2)), (0, (1.2, 1.6))]

ROOTS = ['v4/v4_correct', 'v4/v4_correct_s1', 'v4/v4_correct_s2',
         'v4/v4_correct_s3']
CHEAP = ['cnn_only', 'random_forest', 'svm_rbf']
FULL5 = ['cnn_only', 'lstm_central', 'stgcn', 'random_forest', 'svm_rbf']
# the ROC uses the stored confidence-weighted model, which is what Table 7 reports
OUT = 'out/figs'


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', pad_inches=0.04,
                facecolor='white')
    plt.close(fig)
    print('wrote', name)


def conf_avg(ps):
    P = np.stack(ps, 0)
    W = P.max(2)
    W = W / W.sum(0, keepdims=True)
    return np.einsum('mn,mnk->nk', W, P)


def gather():
    MODELS = FULL5 + ['helm', 'non_graph_ensemble']
    y, S, yp_g, g_score = [], {m: [] for m in MODELS}, [], []
    for r in ROOTS:
        for k in range(5):
            ref = np.load(f'{r}/predictions/svm_rbf/fold{k}.npz')
            y.append(ref['y_true'])
            lp = np.load(f'{r}/predictions_lowpower/fold{k}.npz')
            yp_g.append(lp['y_pred'])
            g_score.append(lp['y_score'])
            for m in MODELS:
                S[m].append(np.load(f'{r}/predictions/{m}/fold{k}.npz')['y_score'])
    return (np.concatenate(y), np.concatenate(yp_g), np.concatenate(g_score),
            {m: np.concatenate(S[m]) for m in MODELS})


y, yp_gated, g_score, S = gather()
Pf = conf_avg([S[m] for m in FULL5])

# ------------------------------------------------- Figure 3: confusion
LAB = ['correct', 'incorrect']
M = np.zeros((2, 2))
for a, c in zip(y, yp_gated):
    M[int(a), int(c)] += 1
Rn = M / M.sum(1, keepdims=True) * 100
ramp = LinearSegmentedColormap.from_list('accent', ['#ffffff', ACCENT])
fig, ax = plt.subplots(figsize=(3.9, 3.25))
ax.imshow(Rn, cmap=ramp, vmin=0, vmax=100)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{Rn[i, j]:.1f}%\n({int(M[i, j]):,})', ha='center',
                va='center', fontsize=8.6,
                color='white' if Rn[i, j] > 55 else INK)
ax.set_xticks([0, 1], LAB)
ax.set_yticks([0, 1], LAB)
ax.set_xlabel('predicted')
ax.set_ylabel('actual')
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
save(fig, 'fig3_confusion')

# ------------------------------------------------- Figure 4: ROC
series = [('Confidence-weighted fusion', S['non_graph_ensemble'][:, 1]),
          ('RBF support vector machine', S['svm_rbf'][:, 1]),
          ('Energy-gated path', g_score[:, 1])]
fig, ax = plt.subplots(figsize=(3.6, 3.15))
for i, (lbl, sc) in enumerate(series):
    fpr, tpr, _ = roc_curve(y, sc)
    ax.plot(fpr, tpr, linestyle=LS[i], color=C[i], lw=1.3,
            label=f'{lbl}  ({auc(fpr, tpr):.3f})')
ax.plot([0, 1], [0, 1], ':', color='#a8a8a8', lw=0.8)
ax.set_xlabel('false positive rate')
ax.set_ylabel('true positive rate')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.003)
ax.legend(loc='lower right', fontsize=7.6)
ax.grid(True, alpha=0.6)
ax.set_axisbelow(True)
save(fig, 'fig4_roc')

# ------------------------------------------------- Figure 5: accuracy vs cost
sub = json.load(open('out/subsets_v4.json'))
fig, ax = plt.subplots(figsize=(3.9, 2.9))
for r in sub:
    ax.scatter(r['cost'], r['acc'], s=27, color=ACCENT, zorder=3,
               edgecolor='white', linewidth=0.7)
gp = next(r for r in sub if 'gated path' in r['label'])
al = next(r for r in sub if r['label'] == 'All five learners')
for r, dx_, dy_, ha in ((gp, 0.13, -0.45, 'left'), (al, -0.13, 0.32, 'right')):
    ax.annotate(r['label'].replace(' (gated path)', ''), (r['cost'], r['acc']),
                xytext=(r['cost'] + dx_, r['acc'] + dy_), fontsize=7.6, ha=ha,
                color=INK)
ax.set_xlabel('neural inference cost per sample (ms)')
ax.set_ylabel('correctness accuracy (%)')
ax.grid(True, alpha=0.6)
ax.set_axisbelow(True)
save(fig, 'fig5_cost')

# ------------------------------------------------- Figure 6: per charge
sess = json.load(open('out/session_v4.json'))
labels = [r['label'].replace('Gate + escalation', 'Gate + esc.')
          for r in sess['rows']]
done = [r['done'] for r in sess['rows']]
corr = [r['correct'] for r in sess['rows']]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(5.7, 3.3))
ax.bar(x - 0.19, done, 0.38, color=PALE, edgecolor=ACCENT, linewidth=0.8,
       label='assessments completed')
ax.bar(x + 0.19, corr, 0.38, color=ACCENT, label='correct assessments')
for xi, (d, c) in enumerate(zip(done, corr)):
    ax.text(xi - 0.19, d + 40, f'{d:,.0f}', ha='center', fontsize=7.6)
    ax.text(xi + 0.19, c + 40, f'{c:,.0f}', ha='center', fontsize=7.6)
ax.axhline(sess['N'], ls=(0, (4, 2.4)), color=MUTE, lw=0.8)
ax.text(len(labels) - 0.45, sess['N'] + 58, f"session of {sess['N']:,}",
        ha='right', fontsize=7.6, color=MUTE)
ax.set_xticks(x, labels, fontsize=8.2)
ax.set_ylabel('assessments per charge')
ax.set_ylim(0, sess['N'] * 1.14)
ax.legend(fontsize=8.2, loc='upper left')
ax.grid(True, axis='y', alpha=0.6)
ax.set_axisbelow(True)
save(fig, 'fig6_charge')
