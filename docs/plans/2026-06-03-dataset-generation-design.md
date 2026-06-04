# E-Eye Dataset Generation Design

## Goal

Build the bottom-up dataset generation pipeline for the E-Eye manuscript through Phase 8, without starting the CNN or MLP training work.

## Scope

The implementation covers:

1. Hardware data capture contract: `video.mp4` plus `distance.csv`
2. Frame extraction from video
3. Pupil circle detection using OpenCV Hough circles
4. Frame quality filtering using detection status and Laplacian variance
5. Uniform sampling to `T = 10`
6. Structured feature extraction
7. Metadata generation
8. CNN dataset instance creation

The machine-learning branches, fusion layer, regression head, training, and Flask deployment remain out of scope.

## Architecture

The code is organized as a Python package under `src/eeye_pipeline`. Each phase has a small module with plain functions and dataclasses so the pipeline can run as individual steps or as one session processor.

Raw and generated data stay out of Git. By default, capture and processed outputs are written below `data/processed`, which is already ignored by the repository.

## Data Flow

Input session:

```text
session_001/
    video.mp4
    distance.csv
```

Processing outputs:

```text
session_001/
    frames/
    valid_frames/
    quality_manifest.csv
    selected_frames.csv

data/processed/dataset/
    metadata.csv
    instance_001/
        frame1.png
        ...
        frame10.png
        frames.npy
```

## Capture Strategy

The capture module supports two paths:

- `mock`: creates synthetic EPR-like videos and distance logs on any development machine.
- `picamera2`: provides Raspberry Pi capture hooks while importing Pi-only dependencies lazily so Windows development does not fail.

The ToF sensor is represented by a distance-sensor interface. The mock sensor returns stable distance values; the Pi implementation can later be wired to the exact ToF library used by the hardware team.

## Processing Rules

Pupil detection converts frames to grayscale, applies Gaussian blur, runs `cv2.HoughCircles`, and chooses the largest dark circle candidate.

Quality filtering rejects frames when pupil detection fails or Laplacian variance falls below the configured threshold.

Uniform sampling uses `np.linspace(0, len(valid_frames) - 1, T, dtype=int)`. If fewer than `T` valid frames survive, repeated indices are allowed so the downstream CNN instance still has exactly 10 frames, while the manifest preserves the true valid-frame count.

Structured features are:

```text
[
    mean_pupil,
    var_pupil,
    mean_brightness,
    var_brightness,
    distance
]
```

Distance is the mean of `distance.csv` for the session.

## CLI

The command line entrypoint is `python -m eeye_pipeline.cli`.

Expected commands:

- `capture`: create a session using mock or Pi capture mode.
- `extract-frames`: extract `frames/frame_0000.png` style files.
- `detect-pupil`: print one frame's pupil detection JSON.
- `process-session`: run Phases 2 through 8 for one recorded session.

## Testing

Tests use synthetic images and videos. They validate detection, sampling, brightness masking, feature aggregation, CNN instance creation, and the end-to-end session processor.
