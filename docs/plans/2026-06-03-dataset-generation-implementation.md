# Dataset Generation Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build the E-Eye dataset generation pipeline through metadata and CNN instance creation.

**Architecture:** Implement a small Python package with one module per processing phase. Keep Raspberry Pi-specific imports lazy and provide mock capture for local development.

**Tech Stack:** Python 3.11, OpenCV, NumPy, pandas, pytest.

---

### Task 1: Tests and Packaging

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `tests/test_dataset_pipeline.py`

**Step 1:** Write failing tests for sampling, detection, features, CNN instance creation, and end-to-end processing.

**Step 2:** Run `python -m pytest -q` and verify tests fail because package functions are missing.

### Task 2: Core Processing Modules

**Files:**
- Create: `src/eeye_pipeline/detection.py`
- Create: `src/eeye_pipeline/quality.py`
- Create: `src/eeye_pipeline/sampling.py`
- Create: `src/eeye_pipeline/features.py`

**Step 1:** Implement minimal dataclasses and functions needed by the tests.

**Step 2:** Run `python -m pytest -q`.

### Task 3: Dataset and Metadata Outputs

**Files:**
- Create: `src/eeye_pipeline/frames.py`
- Create: `src/eeye_pipeline/dataset.py`
- Create: `src/eeye_pipeline/metadata.py`
- Create: `src/eeye_pipeline/pipeline.py`

**Step 1:** Implement frame extraction, filtering manifest, sampled-frame manifest, metadata append, and CNN instance export.

**Step 2:** Run `python -m pytest -q`.

### Task 4: Capture and CLI

**Files:**
- Create: `src/eeye_pipeline/capture.py`
- Create: `src/eeye_pipeline/cli.py`
- Modify: `README.md`

**Step 1:** Add mock capture and lazy Pi capture hooks.

**Step 2:** Add CLI commands for capture, extraction, one-frame detection, and full session processing.

**Step 3:** Document local usage and phase mapping.

**Step 4:** Run `python -m pytest -q` and basic CLI smoke commands.
