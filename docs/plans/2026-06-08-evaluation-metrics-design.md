# Evaluation Metrics Design

## Goal

Add a reusable metrics layer for E-Eye prediction evaluation that supports future Chapter 4 reporting and later ablation analysis.

## Approved Scope

Create:

```text
src/eeye_pipeline/evaluation.py
tests/test_evaluation.py
```

The module evaluates arrays of continuous refractive-error targets:

```python
actual = [
    [sphere, cylinder],
    ...
]

predicted = [
    [sphere, cylinder],
    ...
]
```

## Metrics

The output dictionary includes:

- `sphere_mae`
- `cylinder_mae`
- `overall_mae`
- `sphere_pm_0_50_accuracy`
- `cylinder_pm_0_50_accuracy`
- `both_pm_0_50_accuracy`
- `sphere_pearson_r`
- `cylinder_pearson_r`
- `sphere_bland_altman_bias`
- `sphere_bland_altman_lower_loa`
- `sphere_bland_altman_upper_loa`
- `cylinder_bland_altman_bias`
- `cylinder_bland_altman_lower_loa`
- `cylinder_bland_altman_upper_loa`
- `n_samples`

## Edge Cases

The module raises `ValueError` when:

- input is empty
- `actual` and `predicted` lengths differ
- either input is not shaped as `(n, 2)`

Pearson correlation returns `None` when:

- there are fewer than two samples
- either input series has constant values

## Bland-Altman

The agreement calculation uses:

```text
difference = predicted - actual
bias = mean(difference)
lower_loa = bias - 1.96 * std(difference)
upper_loa = bias + 1.96 * std(difference)
```

The standard deviation uses population standard deviation (`ddof=0`) for deterministic small-sample reporting in this utility.

## Future Use

The same `summarize_predictions()` function can evaluate full CNN-MLP predictions, CNN-only ablation predictions, MLP-only ablation predictions, and low-data baseline predictions.
