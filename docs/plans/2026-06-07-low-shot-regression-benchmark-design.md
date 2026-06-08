# Low-Shot Regression Benchmark Design

## Goal

Add a conservative supplementary benchmark for E-Eye that evaluates refractive-error estimation under limited labeled-data conditions without claiming a full meta-learning system.

## Scope

The benchmark asks how well simple low-data regressors estimate `sphere` and `cylinder` when only `k` labeled support examples are available per refractive group. It is supplementary to the main transfer-learning CNN-MLP method and should be described as a low-shot feasibility evaluation, not as the primary model.

The benchmark does not replace clinical ground truth, does not infer labels for unlabeled LPW data, and does not implement MAML, episodic meta-learning, or a full Prototypical Networks training procedure.

## Design

The implementation adds a `low_shot` module that loads labeled E-Eye dataset instances from:

- `metadata.csv`, containing `instance_id`, `sphere`, `cylinder`, and structured fields
- per-instance frame tensors saved as `frames.npy` or `tensor.npy`

Each instance is converted into a lightweight feature vector:

- image-sequence mean intensity
- image-sequence standard deviation
- mean frame intensity
- variance of frame intensity across the short sequence
- mean absolute temporal frame difference
- structured physical fields when available: `distance`, `mean_pupil`, `var_pupil`, `mean_brightness`, and `var_brightness`

The support set is sampled with `k` examples per refractive group:

- myopia: `sphere < -0.50`
- emmetropia: `-0.50 <= sphere <= +0.50`
- hyperopia: `sphere > +0.50`

Sampling is subject-aware when a `subject_id` column exists. Any subject selected for the support set is excluded from the query set to avoid left-eye/right-eye leakage.

## Baselines

Two low-data baselines are included:

- Ridge regression, implemented with NumPy closed-form regularized least squares.
- Nearest-prototype regression, where each refractive group is represented by the mean support feature vector and mean continuous target values. The closest group prototype supplies the predicted `sphere` and `cylinder`.

## Metrics

The benchmark reports:

- sphere MAE
- cylinder MAE
- overall MAE
- sphere ±0.50 D accuracy
- cylinder ±0.50 D accuracy
- both-output ±0.50 D accuracy
- Pearson correlation for each output only when at least two query samples and non-zero target variance are available

Bland-Altman analysis remains part of the main model evaluation. For very small low-shot query sets, it should be interpreted descriptively rather than as a strong inferential claim.

## Manuscript Framing

The manuscript should state that the initial E-Eye dataset is expected to be small, so the study includes a supplementary low-shot regression benchmark to measure performance under limited labeled-data conditions. Transfer learning remains the main CNN strategy, while the low-shot benchmark provides an additional feasibility check using repeated `k`-shot support sampling and simple reproducible regression baselines.
