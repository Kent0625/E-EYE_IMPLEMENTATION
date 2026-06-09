# Schema Contract Metadata Upgrade Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add explicit metadata schema contracts and upgrade supervised E-Eye metadata with `distance_cm`, `subject_id`, and `eye_side`.

**Architecture:** Add `src/eeye_pipeline/schema.py` as the single source of required metadata columns for LPW transfer, supervised E-Eye data, low-shot benchmarking, and model-training data. Update supervised metadata writing, session processing, CLI arguments, and low-shot feature extraction to use the stricter schema while retaining `distance` fallback only for legacy low-shot metadata.

**Tech Stack:** Python, pandas, NumPy, pytest.

---

### Task 1: Add Failing Schema Tests

**Files:**
- Create: `tests/test_schema.py`
- Modify: `tests/test_dataset_pipeline.py`
- Modify: `tests/test_low_shot.py`

**Steps:**
1. Test valid supervised E-Eye metadata with `subject_id`, `eye_side`, `sphere`, `cylinder`, `distance_cm`, and structured features.
2. Test LPW transfer metadata rejects `sphere` and `cylinder`.
3. Test low-shot metadata requires `subject_id`.
4. Test model-training metadata requires tensor path plus five MLP features.
5. Update dataset pipeline expectations from `distance` to `distance_cm` and require `subject_id` / `eye_side`.
6. Update low-shot fixtures to prefer `distance_cm` while keeping a legacy `distance` fallback test.

### Task 2: Implement Schema Module

**Files:**
- Create: `src/eeye_pipeline/schema.py`
- Modify: `src/eeye_pipeline/__init__.py`

**Steps:**
1. Define constants for LPW transfer, supervised E-Eye, low-shot, and model-training required columns.
2. Implement validation helpers:
   - `validate_lpw_transfer_metadata()`
   - `validate_supervised_eeye_metadata()`
   - `validate_low_shot_metadata()`
   - `validate_model_training_metadata()`
3. Raise `ValueError` with useful messages for missing or forbidden columns.
4. Export `"schema"` from `eeye_pipeline.__all__`.

### Task 3: Upgrade Supervised Metadata

**Files:**
- Modify: `src/eeye_pipeline/features.py`
- Modify: `src/eeye_pipeline/metadata.py`
- Modify: `src/eeye_pipeline/pipeline.py`
- Modify: `src/eeye_pipeline/cli.py`

**Steps:**
1. Keep `StructuredFeatures.distance` for vector compatibility, but make `as_metadata_row()` emit `distance_cm`.
2. Add `subject_id` and `eye_side` to `append_metadata_row()`.
3. Add `subject_id` and `eye_side` to `process_session()`.
4. Add CLI arguments `--subject-id` and `--eye-side left/right`.
5. Validate supervised rows before writing.

### Task 4: Update Low-Shot And Docs

**Files:**
- Modify: `src/eeye_pipeline/low_shot.py`
- Modify: `README.md`

**Steps:**
1. Prefer `distance_cm` in `STRUCTURED_FEATURE_COLUMNS`.
2. Keep `distance` fallback in `_row_float()` for legacy metadata.
3. Require `subject_id` in low-shot metadata.
4. Update README examples and explanations to use `subject_id`, `eye_side`, and `distance_cm`.

### Task 5: Verify

**Commands:**

```powershell
python -m pytest tests/test_schema.py -q
python -m pytest tests/test_dataset_pipeline.py tests/test_low_shot.py -q
python -m pytest -q
```

Expected: all tests pass.
