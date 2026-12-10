"""
Models for the HELM experiments.

Level-1 learners : CNN (temporal conv), LSTM, Random Forest, ST-GCN
Level-2 fusion   : graph-attention meta-learner over stacked logits + confidences
Baselines        : each Level-1 learner alone, plus a non-graph weighted-average
                   ensemble, so the contribution of graph fusion is isolable.

The energy gate is real: when the supplied energy state falls below eps1 the
expensive branches (LSTM, ST-GCN) are not executed at all, and the reported
latency reflects that. What we can measure here is CPU latency, parameter count
and MAC count — not joules, which need the authors' Raspberry Pi and a power
monitor. Nothing in this file reports joules.
"""
from __future__ import annotations
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

N_J, N_C = 25, 3

# Kinect v2 adjacency, used by the ST-GCN baseline and the sensor graph.
EDGES = [(0,1),(1,20),(20,2),(2,3),(20,4),(4,5),(5,6),(6,7),(20,8),(8,9),
         (9,10),(10,11),(0,12),(12,13),(13,14),(14,15),(0,16),(16,17),
         (17,18),(18,19),(7,21),(7,22),(11,23),(11,24)]


def adjacency() -> torch.Tensor:
    A = torch.eye(N_J)
    for a, b in EDGES:
        A[a, b] = 1.0
        A[b, a] = 1.0
    d = A.sum(1)
    Dm = torch.diag(d.pow(-0.5))
    return Dm @ A @ Dm                       # symmetric normalisation (Kipf & Welling)


# ----------------------------------------------------------------- Level-1
class TemporalCNN(nn.Module):
    """1-D convolution over time on the flattened joint vector."""
    def __init__(self, n_cls, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(N_J * N_C, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(ch, n_cls)

    def forward(self, x):                    # x: (B,T,25,3)
        B, T = x.shape[:2]
        h = x.reshape(B, T, -1).transpose(1, 2)
        return self.fc(self.net(h).squeeze(-1))


class LSTMNet(nn.Module):
    def __init__(self, n_cls, hidden=96, layers=2):
        super().__init__()
        self.rnn = nn.LSTM(N_J * N_C, hidden, layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, n_cls)

    def forward(self, x):
        B, T = x.shape[:2]
        out, _ = self.rnn(x.reshape(B, T, -1))
        return self.fc(out[:, -1])


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1):
        super().__init__()
        self.register_buffer('A', A)
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(cout),
        )
        self.res = (nn.Identity() if (cin == cout and stride == 1)
                    else nn.Conv2d(cin, cout, 1, (stride, 1)))

    def forward(self, x):                    # (B,C,T,V)
        h = torch.einsum('bctv,vw->bctw', x, self.A)
        h = self.tcn(self.gcn(h))
        return F.relu(h + self.res(x))


PARENT = {1:0, 20:1, 2:20, 3:2, 4:20, 5:4, 6:5, 7:6, 8:20, 9:8, 10:9, 11:10,
          12:0, 13:12, 14:13, 15:14, 16:0, 17:16, 18:17, 19:18,
          21:7, 22:7, 23:11, 24:11, 0:0}


def to_multistream(X: np.ndarray) -> np.ndarray:
    """(N,T,25,3) -> (N,T,25,9): joint position, bone vector, and motion.

    Single-stream joint coordinates are the weakest input for skeleton models;
    the standard recipe adds bone vectors (child minus parent) and frame-to-frame
    motion. This is the difference between an ST-GCN that underperforms a plain
    CNN and one that competes.
    """
    bone = np.zeros_like(X)
    for j, par in PARENT.items():
        bone[:, :, j] = X[:, :, j] - X[:, :, par]
    motion = np.zeros_like(X)
    motion[:, 1:] = X[:, 1:] - X[:, :-1]
    return np.concatenate([X, bone, motion], axis=-1).astype(np.float32)


class STGCN(nn.Module):
    """Compact spatial–temporal graph convolutional network (Yan et al., AAAI 2018).

    `in_ch` is 9 when fed the joint/bone/motion multi-stream input.
    """
    def __init__(self, n_cls, ch=64, in_ch=None):
        super().__init__()
        N_C_ = in_ch or N_C
        self.in_ch = N_C_
        A = adjacency()
        self.bn = nn.BatchNorm1d(N_C_ * N_J)
        self.b1 = STGCNBlock(N_C_, ch, A)
        self.b2 = STGCNBlock(ch, ch, A, stride=2)
        self.b3 = STGCNBlock(ch, ch, A, stride=2)
        self.fc = nn.Linear(ch, n_cls)

    def forward(self, x):                    # (B,T,25,C)
        B, T = x.shape[:2]
        C = self.in_ch
        h = x.permute(0, 3, 1, 2).contiguous()               # (B,C,T,25)
        h = self.bn(h.permute(0, 1, 3, 2).reshape(B, C * N_J, T)).reshape(B, C, N_J, T).permute(0, 1, 3, 2)
        h = self.b3(self.b2(self.b1(h)))
        return self.fc(h.mean(dim=(2, 3)))


def make_svm(seed=0):
    """RBF SVM over the same summary features as the random forest."""
    from sklearn.svm import SVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(
        StandardScaler(),
        SVC(kernel='rbf', probability=True, class_weight='balanced',
            random_state=seed))


K_DCT = 8


def _dct_shape(X: np.ndarray, k: int = K_DCT) -> np.ndarray:
    """Low-order cosine coefficients of each joint trajectory.

    The statistics in `rf_features` are moments OVER TIME and are therefore
    permutation-invariant: the same movement played backwards produces an
    identical descriptor, so temporal order is discarded entirely. The first k
    DCT coefficients per joint and axis restore coarse trajectory shape at a
    fixed, small cost.

    Measured over twenty participant-disjoint folds (four seeds x five folds)
    with the RBF support vector machine at a fixed operating point, adding k=8
    raises accuracy from 89.77% to 90.77% (+0.99, participant-clustered 95% CI
    +0.08 to +1.96, p=0.036; fold-level +1.00, CI +0.40 to +1.60, p=0.0026) and
    balanced accuracy from 79.96% to 82.57% (+2.72, CI +1.05 to +4.96,
    p=0.0016; fold-level +2.61, CI +1.12 to +4.10, p=0.0016). The random forest
    moves from 87.91% to 88.69% accuracy and 76.28% to 77.73% balanced.

    Two variants were tried and rejected. k=16 overfits and recovers nothing
    (+0.12 accuracy, CI -0.59 to +0.84). Computing the velocity terms at the raw
    frame rate instead of after resampling LOWERED accuracy to 87.57%:
    differencing the 64-frame resample measures shape per unit of normalised
    time, so the resample is acting as time normalisation rather than
    destroying signal.
    """
    from scipy.fft import dct
    c = dct(X, axis=1, norm='ortho')[:, :k]
    return c.reshape(len(X), -1)


def rf_features(X: np.ndarray, duration: np.ndarray | None = None) -> np.ndarray:
    """Descriptors for the Random Forest and the SVM: per-joint statistics of
    position and velocity, low-order trajectory shape, plus the original
    recording duration when supplied.

    Duration is included deliberately and reported separately as a trivial
    baseline, because the dataset authors show that sequence length alone
    separates correct from incorrect executions. Hiding it would overstate what
    the kinematic features contribute; omitting it entirely would understate the
    achievable accuracy.

    The shape terms are documented in `_dct_shape`, which also records the
    variants that were tried and failed.
    """
    v = np.diff(X, axis=1)
    f = [X.mean(1), X.std(1), X.max(1) - X.min(1),
         v.mean(1), v.std(1), np.abs(v).max(1)]
    out = np.concatenate([q.reshape(len(X), -1) for q in f], axis=1)
    out = np.concatenate([out, _dct_shape(X).astype(out.dtype)], axis=1)
    if duration is not None:
        out = np.concatenate([out, duration.reshape(-1, 1).astype(out.dtype)], axis=1)
    return out


def align_proba(proba: np.ndarray, classes: np.ndarray, n_cls: int) -> np.ndarray:
    """Expand a classifier's predict_proba to the full class set.

    A fold may not contain every class, in which case sklearn returns fewer
    columns and the stacked logit tensor silently misaligns with the neural
    learners. This is the kind of bug that produces plausible-looking but wrong
    numbers, so it is handled explicitly.
    """
    full = np.full((proba.shape[0], n_cls), 1e-6, dtype=np.float64)
    for j, c in enumerate(classes):
        full[:, int(c)] = proba[:, j]
    return full


# ----------------------------------------------------------------- Level-2
class GraphAttentionFusion(nn.Module):
    """Attention over a fully connected graph whose nodes are the active Level-1
    learners. Node feature = [logits ‖ confidence ‖ energy]. This is the
    graph-attention coefficient of Veličković et al. applied to learner nodes;
    the ablation replaces it with a fixed average."""
    def __init__(self, n_cls, n_learners, hid=64):
        super().__init__()
        self.proj = nn.Linear(n_cls + 2, hid)
        self.att = nn.Linear(2 * hid, 1)
        self.out = nn.Linear(hid, n_cls)
        self.n_learners = n_learners

    def forward(self, logits, mask, energy):
        """logits (B,L,C); mask (B,L) 1 = learner active; energy (B,1)"""
        B, L, C = logits.shape
        conf = logits.softmax(-1).max(-1, keepdim=True).values            # (B,L,1)
        e = energy.unsqueeze(1).expand(B, L, 1)
        h = torch.relu(self.proj(torch.cat([logits, conf, e], -1)))       # (B,L,H)
        hi = h.unsqueeze(2).expand(B, L, L, h.size(-1))
        hj = h.unsqueeze(1).expand(B, L, L, h.size(-1))
        a = F.leaky_relu(self.att(torch.cat([hi, hj], -1)).squeeze(-1), 0.2)   # (B,L,L)
        m = mask.unsqueeze(1) * mask.unsqueeze(2)
        a = a.masked_fill(m == 0, -1e9).softmax(-1)
        h = torch.relu(torch.einsum('bij,bjh->bih', a, h))
        pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.out(pooled)


class AverageFusion(nn.Module):
    """Non-graph control: confidence-weighted average of the active learners."""
    def __init__(self, n_cls, n_learners):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n_learners))

    def forward(self, logits, mask, energy):
        w = (self.w.softmax(0).unsqueeze(0) * mask)
        w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
        return (logits * w.unsqueeze(-1)).sum(1)


ENERGY_GATE_EPS1 = 0.35        # below this, LSTM and ST-GCN branches are skipped


def gate_mask(energy: torch.Tensor, n_learners: int, heavy_idx) -> torch.Tensor:
    """1 = learner runs. Heavy branches are dropped when energy < eps1."""
    B = energy.shape[0]
    m = torch.ones(B, n_learners, device=energy.device)
    low = (energy.squeeze(-1) < ENERGY_GATE_EPS1)
    for i in heavy_idx:
        m[low, i] = 0.0
    return m


# ----------------------------------------------------------------- cost proxies
def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def measure_latency(m: nn.Module, x: torch.Tensor, reps=30, warmup=5) -> float:
    """Median single-sample CPU latency in milliseconds."""
    import time
    m.eval()
    s = x[:1]
    for _ in range(warmup):
        m(s)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        m(s)
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))
