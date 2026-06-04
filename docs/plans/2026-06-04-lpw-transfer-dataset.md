# LPW Transfer Dataset Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an LPW transfer-preprocessing path that exports CNN-ready, unlabeled pupil-sequence instances.

**Architecture:** Add a dedicated LPW module that reuses existing detection, quality, sampling, and feature helpers. Expose it through the existing CLI while keeping LPW outputs separate from the supervised E-Eye metadata pipeline.

**Tech Stack:** Python 3.11, OpenCV, NumPy, pandas, pytest.

---

### Task 1: LPW Tests

**Files:**
- Create: `tests/test_lpw_transfer.py`

**Step 1: Write failing tests**

Cover annotation parsing, one synthetic LPW video instance, metadata safety, tensor output shape, and participant-folder batch processing.

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_lpw_transfer.py -q`

Expected: FAIL because `eeye_pipeline.lpw_transfer` does not exist yet.

### Task 2: LPW Transfer Module

**Files:**
- Create: `src/eeye_pipeline/lpw_transfer.py`
- Modify: `src/eeye_pipeline/__init__.py`

**Step 1: Implement annotation parsing**

Parse each annotation row as `x y` floats and preserve selected annotation centers in metadata.

**Step 2: Implement instance preparation**

Read video frames, run Hough detection, compute blur score, reject frames outside annotation tolerance, uniformly sample `T = 10`, save resized grayscale frames under `frames/`, save `tensor.npy`, and write `metadata.json`.

**Step 3: Implement participant preparation**

Process every `.avi` with matching `.txt` in a participant folder and write `lpw_transfer_index.csv`.

**Step 4: Run tests**

Run: `python -m pytest tests/test_lpw_transfer.py -q`

Expected: PASS.

### Task 3: CLI and Documentation

**Files:**
- Modify: `src/eeye_pipeline/cli.py`
- Modify: `README.md`

**Step 1: Add CLI command**

Add `prepare-lpw-transfer` with `--participant-dir`, `--output-root`, `--sample-count`, `--blur-threshold`, and `--annotation-tolerance-px`.

**Step 2: Document methodology-safe usage**

Document that LPW is only for transfer-preprocessing feasibility and does not supply supervised refractive labels.

**Step 3: Run full tests**

Run: `python -m pytest -q`

Expected: PASS.

### Task 4: Generate LPW/1 Outputs

**Files:**
- Generate: `data/processed/lpw_transfer/`

**Step 1: Run CLI**

Run:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli prepare-lpw-transfer `
  --participant-dir LPW/1 `
  --output-root data/processed/lpw_transfer
```

**Step 2: Verify outputs**

Confirm instance folders, `frames/`, `tensor.npy`, `metadata.json`, and `lpw_transfer_index.csv` exist. Load each tensor and confirm shape `(10, 224, 224, 1)`.
