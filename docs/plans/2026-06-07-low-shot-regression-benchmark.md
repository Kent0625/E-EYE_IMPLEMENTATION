# Low-Shot Regression Benchmark Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a supplementary low-shot regression benchmark for labeled E-Eye tensors and revise the manuscript to describe it conservatively.

**Architecture:** Add a NumPy-based `eeye_pipeline.low_shot` module that loads metadata and tensor files, creates lightweight sequence-plus-structured feature vectors, samples subject-aware `k`-shot support/query splits by refractive group, evaluates ridge and nearest-prototype regression baselines, and exports a JSON/CSV report through the CLI. Revise the latest manuscript DOCX to frame the benchmark as supplementary to transfer learning.

**Tech Stack:** Python 3.11, NumPy, pandas, pytest, python-docx/OOXML for manuscript revision.

---

### Task 1: Low-Shot Tests

**Files:**
- Create: `tests/test_low_shot.py`

**Step 1: Write failing tests**

Cover refractive group assignment, feature-vector creation from a tensor plus metadata row, subject-aware `k`-shot sampling, ridge/prototype evaluation metrics, and CLI report generation.

**Step 2: Run tests to verify failure**

Run: `python -m pytest tests/test_low_shot.py -q`

Expected: FAIL because `eeye_pipeline.low_shot` does not exist yet.

### Task 2: Low-Shot Module

**Files:**
- Create: `src/eeye_pipeline/low_shot.py`

**Step 1: Implement data loading**

Read `metadata.csv`, locate `frames.npy` or `tensor.npy` under each instance folder, and create immutable low-shot instance records with feature vectors and continuous targets.

**Step 2: Implement subject-aware support/query sampling**

Sample exactly `k` support instances per requested refractive group. If `subject_id` exists, exclude matching subjects from the query set.

**Step 3: Implement baselines**

Add ridge regression and nearest-prototype prediction using NumPy only.

**Step 4: Implement metrics and repeated benchmark runner**

Return per-trial and aggregate metrics, skipping Pearson values when the query set is too small or has zero variance.

**Step 5: Run tests**

Run: `python -m pytest tests/test_low_shot.py -q`

Expected: PASS.

### Task 3: CLI and Documentation

**Files:**
- Modify: `src/eeye_pipeline/cli.py`
- Modify: `README.md`

**Step 1: Add CLI command**

Add `low-shot-benchmark` with `--dataset-root`, `--metadata-path`, `--output-dir`, `--k-values`, `--repeats`, `--seed`, and `--ridge-alpha`.

**Step 2: Write report files**

Export `low_shot_summary.csv`, `low_shot_trials.csv`, and `low_shot_report.json`.

**Step 3: Document safe usage**

Explain that this is a supplementary benchmark for labeled E-Eye data only, not supervised training on LPW and not a full meta-learning system.

**Step 4: Run full tests**

Run: `python -m pytest -q`

Expected: PASS.

### Task 4: Manuscript Revision

**Files:**
- Read: `E-Eye_Manuscript_Final_Improved_Methodology.docx`
- Create: `E-Eye_Manuscript_Final_Improved_Methodology_low_shot.docx`

**Step 1: Patch manuscript text**

Add conservative low-shot wording in the contribution section, Chapter 2 transfer-learning section, Chapter 3 training/evaluation section, and limitations where appropriate.

**Step 2: Render and inspect**

Run the document renderer to PNG pages and visually inspect representative changed pages and overall page count. If rendering is unavailable, perform structural DOCX verification and disclose the limitation.

**Step 3: Verify text presence**

Extract DOCX text and confirm it contains "supplementary low-shot regression benchmark" and does not claim a full meta-learning system.

### Task 5: Final Verification

**Files:**
- All touched files

**Step 1: Run full tests**

Run: `python -m pytest -q`

Expected: PASS.

**Step 2: Run a synthetic low-shot CLI smoke test**

Create a tiny labeled fixture under a temp directory and run `low-shot-benchmark`.

Expected: report JSON and CSV files exist, with ridge and nearest-prototype rows.

**Step 3: Check git status**

Run: `git status --short`

Expected: only intentional source, test, docs, README, and manuscript output files are changed or added.
