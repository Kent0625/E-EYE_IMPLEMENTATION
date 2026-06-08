# Modeling Contract Design

## Goal

Add a conservative prediction contract that connects the existing preprocessing pipeline to the local Flask interface while clearly marking current outputs as demo placeholders.

## Approved Direction

Create:

```text
src/eeye_pipeline/modeling.py
```

Then update:

```text
interface/app.py
interface/templates/result.html
```

The implementation introduces `DemoPredictor` now and leaves room for a future `TrainedCNNMLPPredictor` once real labeled E-Eye data and model weights exist.

## Input Contract

The predictor accepts:

```text
frames: shape (10, 224, 224, 1)
```

and five structured features:

```text
mean_pupil_diameter
variance_pupil_diameter
mean_brightness
variance_brightness
working_distance
```

## Output Contract

The predictor returns a `PredictionResult` with:

- sphere
- cylinder_magnitude
- spherical_equivalent
- condition_label
- referral_recommendation
- is_demo_prediction
- warning_message

The warning message remains:

```text
Presentation Demo Only - Not Clinical Output
```

## Behavior

The current `DemoPredictor` validates inputs and produces deterministic placeholder values. It is not a trained medical model. Its purpose is to establish the data handoff between frame tensors, structured MLP-style features, and interface rendering.

Condition labels use spherical equivalent:

- less than `-0.50 D`: possible myopia screening flag
- between `-0.50 D` and `+0.50 D`: within emmetropia screening range
- greater than `+0.50 D`: possible hyperopia screening flag

Referral guidance remains screening-level and recommends optometrist confirmation when the spherical equivalent or cylinder magnitude exceeds the screening threshold.
