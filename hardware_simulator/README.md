# E-Eye Hardware Simulator

This folder contains a standalone presentation simulator for the E-Eye capstone project.

It renders a simple 3D model of the E-Eye hardware layout and a dashboard that simulates short-sequence capture status, working distance, placeholder prediction values, and referral status.

## Safety Label

The simulator displays:

```text
Presentation Simulator Only - Not Clinical Output
```

This is intentional. The simulator is not a trained medical model and should be used only to explain the proposed hardware, data flow, and interface concept during defense or demonstrations.

## Run

From the project root:

```powershell
python -m http.server 8080 -d hardware_simulator
```

Open:

```text
http://localhost:8080
```

The page uses Three.js from a CDN, so the browser needs internet access unless the Three.js files are downloaded and served locally.

## Controls

- `Start Capture`: simulates a 10-frame E-Eye capture sequence.
- `IR Beam`: shows or hides the 850 nm illumination beam.
- `Labels`: shows or hides hardware labels.
- `Adjust Working Distance`: moves the eye target and updates the distance value.
- `Reset View`: restores the default camera angle.

The 3D scene also supports mouse or trackpad rotate and zoom.

## Defense Framing

Use this wording:

```text
This simulator demonstrates the physical layout and data flow of E-Eye:
infrared illumination, camera capture, ToF distance sensing, frame acquisition,
preprocessing, CNN-MLP prediction, and screening output.
```

The displayed values are placeholders for presentation only.
