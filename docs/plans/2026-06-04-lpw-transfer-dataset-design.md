# LPW Transfer Dataset Design

## Goal

Create a methodology-safe LPW preprocessing path that demonstrates feasibility for eye-domain transfer preparation without treating LPW as supervised refractive-error data.

## Scope

LPW is used only for transfer-preprocessing and pupil-localization feasibility. The output proves that the system can ingest public eye-region videos, detect and filter pupil frames, uniformly select `T = 10` frames, compute pupil/brightness summaries, and generate CNN-ready tensors.

This path does not create, infer, or store refractive labels. It must not include `sphere`, `cylinder`, `axis`, `distance_cm`, or autorefractor fields.

## Architecture

Add an LPW-specific module under `src/eeye_pipeline` that wraps the existing preprocessing primitives:

- `detection.detect_pupil`
- `quality.laplacian_variance`
- `sampling.uniform_sample_indices`
- `features.brightness_inside_pupil`

The LPW module reads a participant folder containing `.avi` videos and matching `.txt` annotation files. Each annotation line is parsed as the LPW-provided pupil center for the corresponding frame. The annotation is used only as a public pupil-localization reference and quality guard, not as a refractive label.

## Data Flow

Input:

```text
LPW/1/
    1.avi
    1.txt
    4.avi
    4.txt
    9.avi
    9.txt
```

Output:

```text
data/processed/lpw_transfer/
    instance_lpw_1_1/
        frames/
        tensor.npy
        metadata.json
    instance_lpw_1_4/
        frames/
        tensor.npy
        metadata.json
    instance_lpw_1_9/
        frames/
        tensor.npy
        metadata.json
    lpw_transfer_index.csv
```

## Quality Rules

A frame is valid when all conditions pass:

- OpenCV Hough-circle pupil detection succeeds.
- Laplacian variance is at or above the configured blur threshold.
- The detected pupil center is within the configured tolerance of the LPW annotation center for that frame.

This avoids overclaiming when Hough circles lock onto eyelashes, eyelids, or reflections.

## Metadata

Each instance metadata file contains legitimate LPW/preprocessing fields only:

- `participant_id`
- `video_id`
- `frame_dir`
- `num_frames`
- `selected_frame_indices`
- `mean_pupil`
- `var_pupil`
- `mean_brightness`
- `var_brightness`
- `lpw_annotation_fields`
- `tensor_shape`
- `quality_status`

The CSV index summarizes the same instance-level outputs and points to the frame directory, tensor file, and metadata file.

## Defense Line

LPW was not used as supervised refractive-error training data because it does not provide sphere, cylinder, or autorefractor ground-truth labels. Instead, it was used only to validate the transfer-learning preprocessing path: video ingestion, frame extraction, pupil localization, quality filtering, fixed `T = 10` sampling, feature summarization, and CNN-ready tensor generation. The final E-Eye regression model still requires locally collected EPR recordings paired with clinical autorefractor measurements.
