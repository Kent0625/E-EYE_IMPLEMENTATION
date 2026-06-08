# E-Eye Local Interface Demo

This folder contains a Flask-style mock of the local E-Eye results interface.

It demonstrates the final operator workflow:

```text
Home page -> Start demo capture -> Processing screen/status -> Result page
```

The displayed prediction values are placeholders. This interface is not a trained medical model and does not produce clinical or prescription output.

## Safety Label

Each screen displays:

```text
Presentation Demo Only - Not Clinical Output
```

The result page also includes:

```text
This result is for screening only. Please refer to a licensed optometrist for confirmation.
Para sa screening lamang. Magpakonsulta sa lisensyadong optometrist para sa kumpirmasyon.
```

## Run

From the project root:

```powershell
python interface/app.py
```

Open:

```text
http://localhost:5000
```

## Result Fields

The result screen shows:

- patient / eye ID
- sphere prediction placeholder
- cylinder magnitude placeholder
- spherical equivalent placeholder
- condition label
- referral recommendation
- pupil thumbnail placeholder
- capture status
- frame count
- working distance

The placeholder result now comes from `eeye_pipeline.modeling.DemoPredictor`.
That predictor validates the future CNN input tensor shape and the five MLP-style
physical features, then returns a `PredictionResult` with the required warning
flag. Replace `DemoPredictor` with a trained CNN-MLP predictor only after real
model weights and labeled E-Eye data are available.
