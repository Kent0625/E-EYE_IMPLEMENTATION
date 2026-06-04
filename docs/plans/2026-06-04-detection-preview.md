# Detection Preview Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a visual detection preview so nontechnical viewers can see the pupil detection result, similar to an object-detection demo.

**Architecture:** Add a small visualization module that reads `selected_frames.csv` from a processed session, draws pupil overlays and labels on the selected frames, saves annotated PNGs, and writes a preview MP4. Expose it through the existing CLI as `preview-session`.

**Tech Stack:** Python 3.11, OpenCV, pandas, pytest.

---

### Task 1: Preview Tests

**Files:**
- Create: `tests/test_visualization.py`

**Step 1: Write failing tests**

Test that the preview function reads a synthetic selected-frame manifest, writes `preview_0001.png`, writes `detection_preview.mp4`, and draws visible green overlay pixels.

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_visualization.py -q`

Expected: FAIL because `eeye_pipeline.visualization` does not exist.

### Task 2: Preview Module

**Files:**
- Create: `src/eeye_pipeline/visualization.py`
- Modify: `src/eeye_pipeline/__init__.py`

**Step 1: Implement overlay drawing**

Draw a green circle around the detected pupil, center dot, and simple text labels for detection status, diameter, brightness, and frame index.

**Step 2: Implement session preview export**

Read `selected_frames.csv`, create `preview_frames/`, save annotated PNGs, and create `detection_preview.mp4`.

**Step 3: Run tests**

Run: `python -m pytest tests/test_visualization.py -q`

Expected: PASS.

### Task 3: CLI and README

**Files:**
- Modify: `src/eeye_pipeline/cli.py`
- Modify: `README.md`

**Step 1: Add CLI command**

Add `preview-session --session-dir ... --output-dir ... --fps ...`.

**Step 2: Document visual simulation**

Add beginner-friendly instructions explaining that this creates a detection-preview video.

**Step 3: Run all tests**

Run: `python -m pytest -q`

Expected: PASS.

### Task 4: Generate Demo Preview

**Files:**
- Generate ignored outputs under `data/processed/demo_sessions/session_demo_002/preview_frames/`
- Generate ignored output `data/processed/demo_sessions/session_demo_002/detection_preview.mp4`

**Step 1: Run CLI**

Run:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli preview-session `
  --session-dir data/processed/demo_sessions/session_demo_002
```

**Step 2: Verify outputs**

Confirm preview PNG count is 10 and MP4 exists.
