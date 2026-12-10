"""
IntelliRehabDS loader.

Filename convention (Miron et al., Data 6(5):46, 2021):
    SubjectID_DateID_GestureLabel_RepetitionNo_CorrectLabel_Position.txt
e.g. 303_18_4_10_1_stand.txt

CorrectLabel: 1 = correct, 2 = incorrect, 3 = too poorly executed to label.
Position:     stand | sit | wheelchair | (stand frame support)

Two on-disk forms ship in SkeletonData.zip:

RawData/    frame_nr, body_idx, timestamp, then 25 x (name, tracked, x, y, z, dx, dy)
            = 3 + 25*7 = 178 comma-separated fields. Files may carry "Version"
            header lines, and may contain more than one tracked body — the
            authors' own loader keeps only the majority body index, which is
            reproduced here so our parse matches theirs.
Simplified/ 75 numeric columns per line (the 25 joints' x,y,z).

Both are handled. Untracked joints are written as (0,0,0) by the capture
software; those are treated as missing and filled by temporal interpolation
rather than being fed to the model as origin points.

Reference parser: github.com/alina-miron/intellirehabds (dataio/SkeletonUtils.py)
"""
from __future__ import annotations
import re, sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_JOINTS = 25
N_COORD = 3

# Kinect v2 skeleton hierarchy. Bone lengths are rigid, so the block of 75
# columns that reshapes into (25,3) with near-constant bone lengths over time
# is the coordinate block — a physical test rather than a statistical guess.
BONES = [(0,1),(1,20),(20,2),(2,3),(20,4),(4,5),(5,6),(6,7),(20,8),(8,9),
         (9,10),(10,11),(0,12),(12,13),(13,14),(14,15),(0,16),(16,17),
         (17,18),(18,19),(7,21),(7,22),(11,23),(11,24)]


def _bone_cv(block: np.ndarray) -> float:
    """Mean coefficient of variation of bone length over time, after removing
    per-frame translation. Returns inf for blocks that cannot be metric skeleton
    coordinates — notably the 2D pixel projections, whose ~10^2 magnitudes would
    otherwise yield a spuriously tiny ratio.
    """
    T = block.shape[0]
    if T < 2:
        return np.inf
    P = block.reshape(T, N_JOINTS, N_COORD)
    P = P - P.mean(axis=1, keepdims=True)          # kill translation
    if not np.isfinite(P).all():
        return np.inf
    if np.abs(P).max() > 3.0:                      # metres; pixel columns fail here
        return np.inf
    # every column must actually move: a window overlapping the constant
    # per-joint tracking flags would otherwise score well on its remaining bones
    if (block.std(axis=0) < 1e-9).any():
        return np.inf
    lens, cvs = [], []
    for a, b in BONES:
        d = np.linalg.norm(P[:, a] - P[:, b], axis=1)
        m = d.mean()
        if m > 1e-9:
            lens.append(m)
            cvs.append(d.std() / m)
    if len(cvs) < len(BONES):                      # a degenerate bone means the
        return np.inf                              # window is misaligned
    med = float(np.median(lens))
    if not (0.02 <= med <= 1.0):                   # implausible human bone scale
        return np.inf
    return float(np.mean(cvs))


FNAME_RE = re.compile(
    r'^(?P<subject>\d+)_(?P<date>\d+)_(?P<gesture>\d+)_(?P<rep>\d+)_(?P<correct>\d+)_(?P<position>[A-Za-z_\-]+)$'
)

# Gesture ids in the released filenames run 0..8 (verified against the archive:
# the field takes values {0,...,8}, so it is already zero-based and must NOT be
# decremented). Names follow Table 1 of the dataset paper.
GESTURE_NAMES = {
    0: "Elbow Flexion L",  1: "Elbow Flexion R",
    2: "Shoulder Flexion L", 3: "Shoulder Flexion R",
    4: "Shoulder Abduction L", 5: "Shoulder Abduction R",
    6: "Shoulder Fwd Elevation",
    7: "Side Tap L",       8: "Side Tap R",
}


@dataclass
class Sample:
    path: Path
    subject: int
    date: int
    gesture: int          # 0..8 as stored in the filename
    rep: int
    correct: int          # 1,2,3
    position: str


def parse_name(p: Path) -> Sample | None:
    m = FNAME_RE.match(p.stem)
    if not m:
        return None
    g = m.groupdict()
    return Sample(p, int(g['subject']), int(g['date']), int(g['gesture']),
                  int(g['rep']), int(g['correct']), g['position'].lower())


def index_dataset(root: str | Path) -> list[Sample]:
    root = Path(root)
    out, skipped = [], []
    for p in sorted(root.rglob('*.txt')):
        s = parse_name(p)
        (out if s else skipped).append(s if s else p)
    if skipped:
        print(f"[data] {len(skipped)} file(s) did not match the naming convention, e.g. {skipped[:3]}",
              file=sys.stderr)
    return out


# ----------------------------------------------------------------- raw frames
RAW_FIELDS = 3 + N_JOINTS * 7          # 178, per the authors' loader
JOINT_ORDER: list[str] | None = None   # canonical joint order, fixed by the first raw file


def _looks_raw(path: Path) -> bool:
    with open(path, 'r', errors='replace') as fh:
        for line in fh:
            if 'Version' in line:
                continue
            if line.count(',') + 1 == RAW_FIELDS and re.search(r'[A-Za-z]', line):
                return True
            if line.strip():
                return False
    return False


def _majority_body(path: Path) -> int:
    idx = []
    with open(path, 'r', errors='replace') as fh:
        for line in fh:
            if 'Version' in line or not line.strip():
                continue
            w = line.split(',')
            if len(w) < 2:
                continue
            try:
                idx.append(int(w[1]))
            except ValueError:
                continue
    return Counter(idx).most_common(1)[0][0] if idx else -1


def _read_raw(path: Path):
    """Parse the native IRDS raw format. Returns (T,25,3) and a (T,25) tracked mask."""
    global JOINT_ORDER
    body = _majority_body(path)
    if body == -1:
        return np.zeros((0, N_JOINTS, N_COORD)), np.zeros((0, N_JOINTS), bool)
    frames, masks = [], []
    with open(path, 'r', errors='replace') as fh:
        for line in fh:
            line = line.strip()
            if not line or 'Version' in line:
                continue
            w = line.split(',')
            if len(w) != RAW_FIELDS:
                continue
            try:
                if int(w[1]) != body:
                    continue
            except ValueError:
                continue
            names, xyz, ok = [], [], []
            bad = False
            for j in range(N_JOINTS):
                b = 3 + j * 7
                try:
                    x = float(w[b + 2]); y = float(w[b + 3]); z = float(w[b + 4])
                except ValueError:
                    bad = True
                    break
                names.append(w[b].strip().lstrip('('))
                xyz.append((x, y, z))
                ok.append(not (x == 0.0 and y == 0.0 and z == 0.0))
            if bad:
                continue
            if JOINT_ORDER is None:
                JOINT_ORDER = names
            frames.append(xyz)
            masks.append(ok)
    if not frames:
        return np.zeros((0, N_JOINTS, N_COORD)), np.zeros((0, N_JOINTS), bool)
    return np.asarray(frames, np.float64), np.asarray(masks, bool)


def _fill_untracked(seq: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Linear-interpolate joints the sensor lost, instead of leaving them at the origin."""
    seq = seq.copy()
    T = seq.shape[0]
    for j in range(N_JOINTS):
        good = np.where(ok[:, j])[0]
        if good.size == 0:
            seq[:, j, :] = 0.0
            continue
        if good.size == T:
            continue
        allt = np.arange(T)
        for c in range(N_COORD):
            seq[:, j, c] = np.interp(allt, good, seq[good, j, c])
    return seq


def _read_numeric(path: Path) -> np.ndarray:
    rows = []
    with open(path, 'r', errors='replace') as fh:
        for line in fh:
            line = line.strip().replace(';', ',').replace('\t', ',')
            if not line or 'Version' in line:
                continue
            parts = [q for q in re.split(r'[,\s]+', line) if q]
            vals = []
            for q in parts:
                try:
                    vals.append(float(q))
                except ValueError:
                    vals.append(np.nan)
            rows.append(vals)
    if not rows:
        return np.zeros((0, 0))
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    rows = [r for r in rows if len(r) == width]
    return np.asarray(rows, dtype=np.float64)


def describe_layout(samples: list[Sample], n=8, verbose=True) -> dict:
    """Report which on-disk form was detected, and for the numeric form the
    coordinate offset chosen by the bone-length test, so the parse is auditable."""
    kinds, widths, offsets = Counter(), Counter(), Counter()
    need = N_JOINTS * N_COORD
    for s in samples[:n]:
        if _looks_raw(s.path):
            kinds['raw (178 fields, named joints)'] += 1
            continue
        kinds['numeric (simplified)'] += 1
        a = _read_numeric(s.path)
        if not a.size:
            continue
        widths[a.shape[1]] += 1
        best, best_cv = None, np.inf
        for off in range(0, a.shape[1] - need + 1):
            cv = _bone_cv(a[:, off:off + need])
            if cv < best_cv:
                best, best_cv = off, cv
        offsets[(best, round(best_cv, 4))] += 1
    if verbose:
        print(f"[data] form across {min(n, len(samples))} files: {dict(kinds)}")
        if widths:
            print(f"[data] numeric column widths: {dict(widths)}")
            print(f"[data] detected (coord_offset, bone-length CV): {dict(offsets)}")
        if JOINT_ORDER:
            print(f"[data] joint order from file: {JOINT_ORDER[:6]} ... ({len(JOINT_ORDER)} joints)")
    return {'kinds': dict(kinds), 'widths': dict(widths), 'offsets': dict(offsets)}


def frames_from_file(path: Path, coord_offset: int | None = None) -> np.ndarray:
    """Return (T, 25, 3), whichever on-disk form the file uses."""
    if _looks_raw(path):
        seq, ok = _read_raw(path)
        return _fill_untracked(seq, ok) if seq.shape[0] else seq

    a = _read_numeric(path)
    if a.size == 0:
        return np.zeros((0, N_JOINTS, N_COORD))
    T, W = a.shape
    need = N_JOINTS * N_COORD

    if coord_offset is not None:
        if coord_offset + need > W:
            return np.zeros((0, N_JOINTS, N_COORD))
        return a[:, coord_offset:coord_offset + need].reshape(T, N_JOINTS, N_COORD)

    if W == need:
        block = a
    elif W > need:
        best, best_cv = None, np.inf
        for off in range(0, W - need + 1):
            cv = _bone_cv(a[:, off:off + need])
            if cv < best_cv:
                best, best_cv = off, cv
        block = a[:, (best or 0):(best or 0) + need]
    else:
        return np.zeros((0, N_JOINTS, N_COORD))
    return block.reshape(T, N_JOINTS, N_COORD)


# ----------------------------------------------------------------- preprocess
def normalise(seq: np.ndarray) -> np.ndarray:
    """Body-centred, scale-normalised coordinates. seq: (T,25,3) -> (T,25,3)."""
    if seq.shape[0] == 0:
        return seq
    seq = np.nan_to_num(seq, nan=0.0)
    centre = seq[:, 0:1, :]                       # SpineBase is joint 0 in Kinect v2
    seq = seq - centre
    scale = np.linalg.norm(seq, axis=2).max()
    if scale > 0:
        seq = seq / scale
    return seq


def resample(seq: np.ndarray, T_out: int) -> np.ndarray:
    T = seq.shape[0]
    if T == 0:
        return np.zeros((T_out, N_JOINTS, N_COORD))
    if T == T_out:
        return seq
    idx = np.linspace(0, T - 1, T_out)
    lo = np.floor(idx).astype(int); hi = np.ceil(idx).astype(int)
    w = (idx - lo)[:, None, None]
    return seq[lo] * (1 - w) + seq[hi] * w


def load_matrix(samples: list[Sample], T_out: int = 64, verbose=True, coord_offset=None):
    """Returns X (N,T,25,3), gesture labels, correctness labels, subject ids, meta,
    and the ORIGINAL sequence length of each recording.

    Duration matters: the dataset authors' own `simple_threshold_classifier`
    separates correct from incorrect gestures using sequence length alone, so
    resampling to a fixed T destroys a real signal. It is returned separately and
    reported as a trivial baseline rather than silently discarded or silently used.
    """
    X, meta, dur = [], [], []
    for i, s in enumerate(samples):
        seq = frames_from_file(s.path, coord_offset)
        if seq.shape[0] < 2:
            continue
        dur.append(seq.shape[0])
        X.append(resample(normalise(seq), T_out).astype(np.float32))
        meta.append(s)
        if verbose and (i + 1) % 400 == 0:
            print(f"[data] loaded {i+1}/{len(samples)}")
    X = np.stack(X) if X else np.zeros((0, T_out, N_JOINTS, N_COORD), np.float32)
    y_gesture = np.array([m.gesture for m in meta], np.int64)           # already 0..8
    y_correct = np.array([0 if m.correct == 1 else 1 for m in meta], np.int64)
    subject = np.array([m.subject for m in meta], np.int64)
    duration = np.array(dur, np.int64)
    return X, y_gesture, y_correct, subject, meta, duration


# ----------------------------------------------------------------- CV folds
def subject_folds(subject: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0):
    """Subject-disjoint, class-stratified folds.

    Uses sklearn's StratifiedGroupKFold with subject as the group, which is the
    protocol of the leakage-controlled IRDS benchmark (Frontiers in Medicine,
    2026), so results are comparable to it. The assertion is the point: a subject
    appearing in two folds is the failure mode that inflates published numbers on
    this dataset, and it must be impossible to ship by accident.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for tr, te in sgk.split(np.zeros(len(y)), y, groups=subject):
        assert not (set(subject[tr]) & set(subject[te])), "subject leak between train and test"
        folds.append((tr, te))
    return folds


def split_off_subjects(idx: np.ndarray, subject: np.ndarray, frac: float, rng):
    """Carve a subject-disjoint slice off `idx` (for stacking or early stopping).

    Early stopping on a random slice of the same subjects would select models on
    data from people the model has already seen, which is a milder form of the
    same leak. This keeps that boundary too.
    """
    subs = np.unique(subject[idx])
    rng.shuffle(subs)
    n = max(1, int(round(frac * len(subs))))
    held = set(subs[:n].tolist())
    m = np.array([s in held for s in subject[idx]])
    return idx[~m], idx[m]
