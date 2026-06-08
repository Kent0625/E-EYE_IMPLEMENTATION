# Modeling Contract Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a tested E-Eye prediction contract and connect the Flask demo interface to it.

**Architecture:** `src/eeye_pipeline/modeling.py` owns prediction input validation, result objects, demo prediction behavior, condition labeling, and referral guidance. `interface/app.py` calls `DemoPredictor` with demo frames and features so the UI already follows the future CNN-MLP handoff.

**Tech Stack:** Python, NumPy, Flask, pytest.

---

### Task 1: Add Modeling Tests

**Files:**
- Create: `tests/test_modeling.py`

**Step 1: Test spherical equivalent**

Verify `compute_spherical_equivalent(-1.25, 0.75)` returns `-1.625`.

**Step 2: Test condition labels**

Verify myopia, emmetropia, and hyperopia labels based on spherical equivalent thresholds.

**Step 3: Test referral recommendation**

Verify referral is suggested when spherical equivalent or cylinder magnitude is above threshold, and routine monitoring is returned for values inside threshold.

**Step 4: Test input validation**

Verify invalid frame shape and missing features raise `ValueError`.

**Step 5: Test demo predictor output**

Verify `DemoPredictor.predict()` returns a `PredictionResult` with `is_demo_prediction=True`, the required warning message, and the expected output fields.

### Task 2: Implement Modeling Contract

**Files:**
- Create: `src/eeye_pipeline/modeling.py`
- Modify: `src/eeye_pipeline/__init__.py`

**Step 1: Add constants**

Add:

- `EXPECTED_FRAME_SHAPE = (10, 224, 224, 1)`
- `FEATURE_NAMES`
- `DEMO_WARNING_MESSAGE`

**Step 2: Add `PredictionResult`**

Create a frozen dataclass with:

- `sphere`
- `cylinder_magnitude`
- `spherical_equivalent`
- `condition_label`
- `referral_recommendation`
- `is_demo_prediction`
- `warning_message`

**Step 3: Add helpers**

Implement:

- `compute_spherical_equivalent()`
- `classify_condition()`
- `make_referral_recommendation()`
- `validate_frames()`
- `validate_features()`

**Step 4: Add predictors**

Implement:

- `DemoPredictor`
- `TrainedCNNMLPPredictor` placeholder that raises `NotImplementedError`

**Step 5: Export module**

Add `"modeling"` to `src/eeye_pipeline/__init__.py`.

### Task 3: Connect Interface

**Files:**
- Modify: `interface/app.py`
- Modify: `interface/templates/result.html`
- Modify: `interface/README.md`
- Test: `tests/test_interface_demo.py`

**Step 1: Replace hard-coded prediction values**

Create demo frames and features in `interface/app.py`, call `DemoPredictor.predict()`, and pass the returned result to the template.

**Step 2: Render demo flag**

Update `result.html` to show `is_demo_prediction` and the warning message from the prediction contract.

**Step 3: Update README**

Explain that the interface now calls `eeye_pipeline.modeling.DemoPredictor`, which is a contract/demo layer until trained weights exist.

**Step 4: Update interface test**

Assert the result page includes the demo prediction flag and warning message.

### Task 4: Verify

**Step 1: Run focused modeling tests**

```powershell
python -m pytest tests/test_modeling.py -q
```

Expected: all modeling tests pass.

**Step 2: Run interface tests**

```powershell
python -m pytest tests/test_interface_demo.py -q
```

Expected: all interface tests pass.

**Step 3: Run full suite**

```powershell
python -m pytest -q
```

Expected: all tests pass.

**Step 4: Browser verify**

Open `http://localhost:5000/result?patient_id=P001&eye_side=Right&working_distance=12.0` and verify the warning, demo flag, and result fields render without console errors.
