# Hardware Simulator Design

## Goal

Build a standalone presentation simulator that explains E-Eye as a hardware, software, and interface system without claiming clinical output.

## Approved Direction

Create a browser-based Three.js module under `hardware_simulator/`:

```text
hardware_simulator/
|-- index.html
|-- style.css
|-- main.js
|-- README.md
`-- assets/
```

The first screen is the simulator itself. It should render a 3D E-Eye device with the Raspberry Pi enclosure, NoIR camera lens, 850 nm IR LED, VL53L0X ToF sensor, bandpass filter, fixed housing, an eye target, a camera field-of-view cone, and an IR illumination beam.

## User Interface

The interface has a compact status panel with:

- working distance
- capture state
- frame count
- pupil brightness
- predicted sphere
- predicted cylinder
- spherical equivalent
- referral status

The controls include:

- start/stop capture
- IR beam toggle
- component labels toggle
- working-distance slider
- reset view
- normal rotate and zoom scene controls

The simulator must show this safety label clearly:

```text
Presentation Simulator Only - Not Clinical Output
```

## Architecture

The simulator is a static web module. It uses CDN-loaded Three.js and OrbitControls so it can run without a build step. Device parts are built from simple Three.js geometry rather than external models, keeping the repo small and making the scene easy to modify during capstone revisions.

The status panel is plain HTML/CSS, while `main.js` owns all scene setup, animation, state updates, controls, and responsive resizing.

## Defense Framing

The simulator demonstrates the E-Eye workflow: infrared illumination, camera capture, ToF distance sensing, short-sequence frame acquisition, preprocessing handoff, CNN-MLP placeholder prediction, and screening output. It is not a trained model and must not be presented as clinical software.
