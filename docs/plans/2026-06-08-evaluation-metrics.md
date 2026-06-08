# Evaluation Metrics Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a tested evaluation metrics module for E-Eye sphere/cylinder prediction outputs.

**Architecture:** `src/eeye_pipeline/evaluation.py` validates paired `(n, 2)` arrays and computes MAE, ±0.50 D accuracy, Pearson r, and Bland-Altman agreement values. Tests cover perfect predictions, threshold behavior, invalid inputs, Pearson edge cases, and Bland-Altman calculations.

**Tech Stack:** Python, NumPy, pytest.

---

### Task 1: Add Failing Tests

**Files:**
- Create: `tests/test_evaluation.py`

**Step 1: Test perfect prediction**

Assert MAE values are `0.0`, ±0.50 D accuracies are `1.0`, and `n_samples` matches input length.

**Step 2: Test ±0.50 D accuracy thresholds**

Assert errors at or below `0.50` count as accurate, while larger errors reduce accuracy.

**Step 3: Test validation errors**

Assert empty input, mismatched lengths, and wrong shapes raise `ValueError`.

**Step 4: Test Pearson edge cases**

Assert fewer than two samples and constant values return `None`.

**Step 5: Test Bland-Altman**

Assert bias and limits of agreement match expected `predicted - actual` calculations.

### Task 2: Implement Module

**Files:**
- Create: `src/eeye_pipeline/evaluation.py`
- Modify: `src/eeye_pipeline/__init__.py`

**Step 1: Add `_as_prediction_arrays()`**

Convert inputs to `np.float64`, reject empty arrays, reject mismatched lengths, and require shape `(n, 2)`.

**Step 2: Add metric helpers**

Implement:

- `compute_pm_050_accuracy()`
- `compute_pearson_r()`
- `compute_bland_altman()`
- `compute_regression_metrics()`
- `summarize_predictions()`

**Step 3: Export module**

Add `"evaluation"` to `src/eeye_pipeline/__init__.py`.

### Task 3: Verify

**Step 1: Run focused tests**

```powershell
python -m pytest tests/test_evaluation.py -q
```

Expected: all evaluation tests pass.

**Step 2: Run full suite**

```powershell
python -m pytest -q
```

Expected: all tests pass.
