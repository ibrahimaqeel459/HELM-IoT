# Reproducibility archive

Code accompanying *Energy-Adaptive Hierarchical Ensemble Learning for
Skeleton-Based Movement Assessment in IoT Home Rehabilitation Monitoring*.

Every number, table and figure in the paper is produced by the scripts below
from the public IntelliRehabDS dataset. No proprietary data is required.

## Data

IntelliRehabDS, Zenodo record 4610859 (`SkeletonData.zip`).
Unpack it and point `--data` at the **RawData** directory, not at the parent:
that directory holds 2,589 recordings, of which 2,577 survive the correctness
filter (labels 1 and 2), giving class counts [2047, 530] and 30 participant
identifiers.

## Environment

Python 3.11, CPU PyTorch, scikit-learn, matplotlib, scipy, numpy.

```
conda create -n helm python=3.11 -y
conda activate helm
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scikit-learn matplotlib scipy
```

Known warning. scikit-learn 1.9 and later emit a `FutureWarning` for
`SVC(probability=True)`, once per fit. It is harmless here: the flag is used
only to obtain calibrated class probabilities for the Level-2 fusion head, and
the deprecation concerns the API, not the estimate. The SVM is wrapped in a
`Pipeline` with `StandardScaler`, so standardisation is fitted on training rows
alone within every fold.

The CPU wheel is deliberate. All latencies reported in the paper are
single-core CPU measurements at batch size one; a CUDA build would invalidate
them.

## Stored predictions

`v4/` and `v3/` at the top of this archive hold the per-fold predictions of
every run reported in the paper (`y_true`, `y_pred`, `y_score`, `subject`,
`duration`). With them, every script in `analysis/` runs without the dataset
and without retraining:

```
python analysis/gate_contrast_v4.py
python analysis/v4_stats.py
```

Run the scripts from the top of the archive, the directory that holds `v4/`.
The raw dataset is needed only to retrain the models with the scripts in
`code/`.

## code/

| File | Purpose |
|---|---|
| `irds_data.py` | Dataset indexing, loading, joint interpolation, spine centring, resampling to 64 frames, participant-grouped fold construction |
| `models.py` | Temporal CNN, LSTM, multi-stream ST-GCN, shallow-learner descriptors including the DCT trajectory-shape terms, RBF SVM factory, graph-attention and averaging fusion heads, energy gate mask |
| `run_experiment2.py` | Main experiment: nested participant-disjoint cross-validation, Level-1 learner bank, Level-2 fusion, energy gate, per-fold operating point |
| `exp8_timing.py` | Per-component latency, including the batch sweep that separates fixed per-call overhead from computation |
| `duration_ablation.py` | Duration rows of Table 14: refits the random forest of the stored run with recording duration, without it and on duration alone, and scores a single threshold on recording length (Section 5.5). Needs the dataset. Run from the top of the archive: `python code/duration_ablation.py --data <path>/SkeletonData/RawData --pred v3/v3_correct --seed 0`; the 82.96% of Section 5.5 is the mean of the `length threshold` line over seeds 0 to 3 (`v3_correct`, `v3_correct_s1`, `v3_correct_s2`, `v3_correct_s3`) |

### Reproducing the main results

Correctness assessment, four seeds, five outer folds each (twenty held-out
folds in total):

```
for s in 0 1 2 3; do
  python run_experiment2.py --data <path>/SkeletonData/RawData \
      --task correct --out v4/v4_correct_s$s \
      --k 5 --inner-k 3 --epochs 40 --seed $s --folds all
done
```

Gesture recognition, seed 0:

```
python run_experiment2.py --data <path>/SkeletonData/RawData \
    --task gesture --out v4/v4_gesture --k 5 --inner-k 3 --epochs 40 --seed 0 --folds all
```

Seed 0 of the correctness task is stored as `v4/v4_correct` (no suffix); rename
`v4/v4_correct_s0` to that after the run. The `v3/` folders read by
`v4_stats.py` are the same runs made with the released descriptor set (without
the DCT terms); they are needed only for the v4-minus-v3 comparison, and the
rest of that script's output does not depend on them.

`--seed` sets the outer folds, the inner splits and the network
initialisations together, so each seed is an independent repetition of the
whole cross-validation rather than a re-initialisation on fixed folds.

`--folds` accepts a comma-separated subset (`--folds 3,4`) so an interrupted
run can be resumed; `thresholds.json` is written once all five per-fold files
exist.

### Descriptors

`rf_features` appends eight DCT coefficients per joint and axis to the position
and velocity moments, giving 1,051 columns rather than 451. The moments alone
are invariant to the order in which frames occur, so a movement and its reverse
produce the same vector; the cosine terms restore coarse trajectory shape. The
docstring of `_dct_shape` records the measured effect and the three variants
that were tried and rejected.

Timing:

```
python exp8_timing.py --data <path>/SkeletonData/RawData
```

## analysis/

These operate on the stored per-fold predictions and require no retraining.

| File | Produces |
|---|---|
| `v4_stats.py` | Per-model means over twenty folds, and every paired comparison under both the participant-clustered bootstrap and the fold-level t-test (Tables 6, 7 and 8), including the energy-gate contrast within the graph-attention head |
| `subsets_v4.py` | Learner subsets under leave-one-fold-out weighting (Table 12) |
| `session_v4.py` | Session simulation under discharge (Table 10, Figure 6) |
| `derived_v4.py` | Confusion structure, pooled ROC-AUC, cohort breakdown (Figures 3 and 4, Table 11) |
| `extra_v4.py` | Calibration of the cheap path and the compute-matched escalation control (Section 6.3) |
| `gate_contrast_v4.py` | The energy-gate contrast within each fusion head, on both tasks (Sections 6.3, 7 and 8) |
| `gesture_control_v4.py` | Compute-matched random escalation control on the gesture task (Section 7) |
| `figs_v4.py` | Figures 3 to 6 |
| `fig1_v4.py`, `fig2_v4.py` | Figures 1 and 2 |

Each script is self-contained: run it from the directory holding `v4/`, which
should contain the five run folders (`v4_correct`, `v4_correct_s1`,
`v4_correct_s2`, `v4_correct_s3`, `v4_gesture`). Outputs are written to `out/`
in that directory. `figs_v4.py` reads the JSON files written by
`subsets_v4.py` and `session_v4.py`, so run those two first. `gate_contrast_v4.py` is the one to
read first if you are checking the energy claim: the gate's effect is measured between
two configurations that differ only in which branches execute, with the
Level-2 head held fixed, because a contrast taken across heads would mix
the gate with the choice of fusion rule. They read the stored `.npz` predictions
and need no retraining. One fixed bootstrap seed and 20,000 resamples are used
throughout, so re-running reproduces the published intervals exactly. The
bootstrap resamples participants with replacement and keeps the multiplicity of
each draw, so a participant drawn twice contributes their recordings twice.

## Output layout

Each run directory contains:

```
thresholds.json              per-fold operating points
threshold_fold{k}.json       written as each fold completes
cost_proxies.json            per-branch latency and parameter counts (fold 0)
predictions/<model>/fold{k}.npz      y_true, y_pred, y_score, subject, duration
predictions_lowpower/fold{k}.npz     the energy-gated configuration
```

`subject` is stored with every prediction so that participant-clustered
inference can be reproduced exactly; without it the bootstrap silently
degrades to record-level resampling and understates every interval.

## Notes on reproducing exactly

Fold assignment is deterministic given `--seed`, so the participant groupings
in Table 3 are reproducible. Network training is not bit-reproducible across
platforms: BLAS implementation and library version affect the optimiser
trajectory, and per-fold scores move by a point or two between machines. The
repeated cross-validation exists so that conclusions do not depend on any one
such draw; per-seed gate effects of +2.06, +2.11, +0.84 and +1.30 points
(gated minus ungated within the graph-attention head) are reported in
Section 6.3 for exactly this reason.
