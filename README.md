# LPW + E-Eye Feasibility Pipeline

This project is a starting point for the E-Eye capstone study.

In simple terms, it takes eye videos, finds usable pupil frames, chooses 10 good frames, and turns them into files that can later be used by a deep learning model.

The current code focuses on **dataset preparation only**. It does not train the final CNN/MLP model yet.

## Why This Exists

The E-Eye study needs two different kinds of data work:

1. **LPW transfer-preprocessing data**
   - LPW means "Labelled Pupils in the Wild."
   - It is a public dataset of eye videos with pupil location labels.
   - It is useful for checking whether our software can process real eye videos.
   - It does **not** contain eyeglass prescription values.

2. **Final E-Eye supervised data**
   - This must come from the actual E-Eye device.
   - It needs an EPR video, `distance_cm` reading, eye identity fields, and clinical autorefractor labels.
   - It must include `subject_id` and `eye_side` so train/test splits can avoid subject-level leakage and separate left-eye and right-eye records.
   - These labels are the real `sphere` and `cylinder` values used for final regression training.

Because LPW does not contain `sphere` or `cylinder`, this repository keeps LPW separate from the final E-Eye regression dataset.

## What The Pipeline Does

For each video, the software performs these steps:

1. Reads the eye video.
2. Detects the pupil using OpenCV Hough circles.
3. Rejects bad frames when the pupil is not reliable or the frame is too blurry.
4. Selects 10 frames evenly across the usable part of the video.
5. Measures pupil diameter and brightness.
6. Saves 10 resized frames for CNN input.
7. Saves a NumPy tensor with shape `(10, 224, 224, 1)`.
8. Saves metadata that explains what was created.

## What To Expect When You Run It

When the visual preview command runs, it creates an output that looks like this:

![Example LPW pupil detection preview](docs/assets/lpw_preview_example.png)

In this preview:

- the green circle marks the detected pupil
- the green dot marks the pupil center
- the label shows the selected frame number
- the label also shows pupil diameter and brightness

This image is a single documentation example generated from an LPW preview frame. The raw LPW videos are not included in this GitHub repository.

For LPW, the metadata contains only safe preprocessing fields such as:

```text
participant_id
video_id
frame_dir
num_frames
selected_frame_indices
mean_pupil
var_pupil
mean_brightness
var_brightness
lpw_annotation_fields
tensor_shape
quality_status
```

LPW metadata intentionally does **not** contain:

```text
sphere
cylinder
axis
distance_cm
autorefractor_label
```

Those values must only be used when they are collected from a real E-Eye session.

## Defense Explanation

Use this explanation during panel defense:

> LPW was not used as supervised refractive-error training data because it does not provide sphere, cylinder, or autorefractor ground-truth labels. Instead, it was used only to validate the transfer-learning preprocessing path: video ingestion, pupil localization, quality filtering, fixed T = 10 sampling, feature summarization, and CNN-ready tensor generation. The final E-Eye regression model still requires locally collected EPR recordings paired with clinical autorefractor measurements.

## Folder Guide

```text
src/eeye_pipeline/
    capture.py        mock and Raspberry Pi capture helpers
    frames.py         video-to-frame extraction
    detection.py      pupil detection
    quality.py        blur and quality checks
    sampling.py       fixed T = 10 frame sampling
    features.py       pupil and brightness features
    dataset.py        CNN tensor creation
    metadata.py       supervised E-Eye metadata helper
    schema.py         metadata schema contracts for LPW, supervised E-Eye, low-shot, and model-training data
    modeling.py       prediction contract and demo predictor
    evaluation.py     MAE, +/-0.50 D accuracy, Pearson, and Bland-Altman metrics
    pipeline.py       E-Eye Phase 2 to Phase 8 processing
    lpw_transfer.py   LPW transfer-preprocessing pipeline
    low_shot.py       supplementary low-shot regression benchmark
    visualization.py  visual pupil-detection preview
    cli.py            command line interface

tests/
    automated tests for the pipeline

data/
    dataset notes only
    raw and processed data are not uploaded to GitHub

docs/plans/
    design and implementation notes

docs/assets/
    small README images only
```

## What Is Not Uploaded

Raw videos, generated frames, `tensor.npy` files, manuscript drafts, and large dataset archives are intentionally not uploaded to GitHub.

Only a small README preview image is included so readers know what the visual output should look like.

This protects:

- participant privacy
- dataset license boundaries
- GitHub storage limits
- the correctness of the research claim

The repository uploads the code and guide so another person can recreate the output locally.

## Install Requirements

Open PowerShell in the project folder, then run:

```powershell
python -m pip install -r requirements.txt
```

## Run The Tests

```powershell
python -m pytest -q
```

Expected result:

```text
16 passed
```

## Prepare LPW Transfer Data

Place the LPW dataset folder locally, then run:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli prepare-lpw-transfer `
  --participant-dir LPW/1 `
  --output-root data/processed/lpw_transfer
```

This creates:

```text
data/processed/lpw_transfer/
    instance_lpw_1_1/
        frames/
        preview_frames/
        tensor.npy
        metadata.json
        detection_preview.mp4
    instance_lpw_1_4/
        frames/
        preview_frames/
        tensor.npy
        metadata.json
        detection_preview.mp4
    instance_lpw_1_9/
        frames/
        preview_frames/
        tensor.npy
        metadata.json
        detection_preview.mp4
    lpw_transfer_index.csv
```

Each `tensor.npy` file is ready for the future CNN branch as:

```text
(10, 224, 224, 1)
```

Each `detection_preview.mp4` file is the easy-to-understand visual demo with a green pupil circle.

## Mock E-Eye Session For Development

If the Raspberry Pi hardware is not available yet, create a fake development session:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli capture `
  --mode mock `
  --output-root data/processed/sessions `
  --session-id session_001 `
  --duration-seconds 3 `
  --fps 30 `
  --distance-cm 12.3
```

This creates:

```text
data/processed/sessions/session_001/
    video.mp4
    distance.csv
```

## Process A Labeled E-Eye Session

Use this only when the session has true E-Eye values:

- `video.mp4`
- `distance.csv`
- `subject_id`
- `eye_side`
- `sphere`
- `cylinder`

Command:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli process-session `
  --session-dir data/processed/sessions/session_001 `
  --output-root data/processed/dataset `
  --instance-id 001 `
  --subject-id S001 `
  --eye-side right `
  --sphere -2.50 `
  --cylinder -0.75 `
  --blur-threshold 100
```

This is the path for the final supervised E-Eye regression dataset. The metadata row uses `distance_cm`, not a generic `distance` column. `subject_id` supports subject-level splitting, which helps prevent the same participant from appearing in both support/training and query/test sets. `eye_side` separates left-eye and right-eye records for the same participant.

## Run A Low-Shot Regression Benchmark

After you have a labeled E-Eye dataset with `metadata.csv` and per-instance
`frames.npy` tensors, run the supplementary low-shot benchmark:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli low-shot-benchmark `
  --dataset-root data/processed/dataset `
  --metadata-path data/processed/dataset/metadata.csv `
  --output-dir data/processed/low_shot_report `
  --k-values 1 3 `
  --repeats 20 `
  --seed 42
```

This benchmark simulates limited labeled-data conditions by sampling `k`
labeled support examples per refractive group: myopia, emmetropia, and
hyperopia. It evaluates simple low-data regression baselines:

- ridge regression
- nearest-prototype regression

The output files are:

```text
data/processed/low_shot_report/
    low_shot_summary.csv
    low_shot_trials.csv
    low_shot_report.json
```

Use this as a supplementary feasibility benchmark only. It does not train a
full meta-learning model, and it must not use LPW as supervised refractive-error
data because LPW has no `sphere` or `cylinder` labels.

Low-shot metadata requires `subject_id` so support/query sampling can avoid subject leakage. It also prefers `distance_cm` for the structured distance feature.

## Create A Visual Detection Preview

If you want the simulation to look like an object-detection demo, run this after `process-session`:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli preview-session `
  --session-dir data/processed/sessions/session_001
```

This creates:

```text
data/processed/sessions/session_001/
    preview_frames/
        preview_0001.png
        preview_0002.png
        ...
    detection_preview.mp4
```

The preview shows:

- a green circle around the detected pupil
- a center dot
- the selected frame number
- pupil diameter in pixels
- pupil brightness

This preview is for explanation and defense. The actual machine learning input is still the saved frame sequence and tensor.

## Real LPW Example Run

To run the transfer-preprocessing path using real LPW participant 1 videos:

```powershell
$env:PYTHONPATH="src"
python -m eeye_pipeline.cli prepare-lpw-transfer `
  --participant-dir LPW/1 `
  --output-root data/processed/lpw_transfer_real
```

This creates three LPW transfer instances:

```text
data/processed/lpw_transfer_real/
    instance_lpw_1_1/
    instance_lpw_1_4/
    instance_lpw_1_9/
    lpw_transfer_index.csv
```

Each instance contains:

```text
frames/
preview_frames/
tensor.npy
metadata.json
detection_preview.mp4
```

The green-circle preview is created automatically for each LPW instance. The README image above shows what the expected visual result looks like.

## Current Status

Implemented:

- video capture contract
- frame extraction
- pupil detection
- quality filtering
- uniform T = 10 sampling
- structured feature extraction
- metadata generation
- metadata schema validation for LPW transfer, supervised E-Eye, low-shot, and model-training data
- CNN-ready dataset creation
- LPW transfer-preprocessing path
- visual detection preview frames and MP4
- supplementary low-shot regression benchmark for labeled E-Eye tensors
- hardware presentation simulator
- local Flask-style interface demo
- modeling contract with demo predictor
- evaluation metrics for MAE, +/-0.50 D accuracy, Pearson correlation, and Bland-Altman analysis

Not implemented yet:

- MLP branch
- CNN branch
- late fusion model
- full CNN/MLP training loop
- full meta-learning system
- production Raspberry Pi Flask deployment

Those parts come after the dataset generation pipeline is stable.
