# Hardware Simulator Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a standalone interactive Three.js presentation simulator for the E-Eye hardware/software/interface workflow.

**Architecture:** Add a static `hardware_simulator/` module that runs directly from `index.html` or through a lightweight local static server. Three.js renders simple geometry for the hardware assembly, eye target, camera cone, and IR beam; plain HTML/CSS renders the dashboard and controls.

**Tech Stack:** HTML, CSS, JavaScript modules, Three.js CDN, OrbitControls CDN.

---

### Task 1: Create Simulator Shell

**Files:**
- Create: `hardware_simulator/index.html`
- Create: `hardware_simulator/style.css`
- Create: `hardware_simulator/main.js`
- Create: `hardware_simulator/README.md`
- Create: `hardware_simulator/assets/.gitkeep`

**Step 1: Add HTML shell**

Create `index.html` with:

- a full-page simulator app
- a `<canvas id="scene">`
- a safety banner reading `Presentation Simulator Only - Not Clinical Output`
- a status panel
- controls for capture, IR beam, labels, distance, and reset view
- script import for `main.js`

**Step 2: Add base CSS**

Create a responsive two-column layout for laptop/projector screens and a single-column layout for narrow screens.

**Step 3: Add minimal JS boot**

Initialize a Three.js scene, renderer, camera, lights, and OrbitControls.

**Step 4: Verify shell**

Run:

```powershell
python -m http.server 8080 -d hardware_simulator
```

Expected: `http://localhost:8080` opens a nonblank page with a visible canvas and panel.

### Task 2: Build 3D Hardware Assembly

**Files:**
- Modify: `hardware_simulator/main.js`
- Modify: `hardware_simulator/style.css`

**Step 1: Create device group**

Add helper functions for boxes, cylinders, transparent cones, beams, and labels.

**Step 2: Add simple device geometry**

Render:

- fixed housing
- Raspberry Pi enclosure
- NoIR camera lens
- 850 nm IR LED
- VL53L0X ToF sensor
- bandpass filter
- eye target
- camera field-of-view cone
- IR illumination beam

**Step 3: Add labels**

Add CSS2D labels or sprite-like HTML labels for all components. If CSS2D imports are too fragile from CDN, use lightweight absolute overlay labels computed from 3D coordinates.

**Step 4: Verify scene**

Expected: rotating the scene shows every major component, and labels can be toggled.

### Task 3: Add Simulator State And Controls

**Files:**
- Modify: `hardware_simulator/main.js`
- Modify: `hardware_simulator/index.html`
- Modify: `hardware_simulator/style.css`

**Step 1: Add state object**

Track:

- `capturing`
- `irEnabled`
- `labelsEnabled`
- `workingDistanceCm`
- `frameCount`
- `pupilBrightness`
- placeholder `sphere`
- placeholder `cylinder`

**Step 2: Wire controls**

Implement:

- start/stop capture button
- IR toggle checkbox
- labels toggle checkbox
- working-distance slider
- reset view button

**Step 3: Animate fake capture**

While capturing, increase frame count up to a short-sequence target and update brightness/prediction values smoothly.

**Step 4: Verify controls**

Expected: status values update, IR beam visibility toggles, labels toggle, slider moves the eye target and updates the distance display, and reset returns the camera view.

### Task 4: Polish For Defense

**Files:**
- Modify: `hardware_simulator/style.css`
- Modify: `hardware_simulator/main.js`
- Modify: `hardware_simulator/README.md`

**Step 1: Improve visual clarity**

Use restrained, high-contrast colors: neutral device body, green/teal camera cone, amber IR beam, readable labels, and non-overlapping dashboard text.

**Step 2: Add README**

Document:

- purpose
- how to run
- controls
- defense wording
- safety disclaimer

**Step 3: Browser verify**

Open the page in the in-app browser and check:

- desktop layout
- narrow/mobile layout
- nonblank canvas
- animation works
- text does not overlap

**Step 4: Run repo tests**

Run:

```powershell
python -m pytest -q
```

Expected: existing Python tests still pass or any unrelated failures are reported clearly.
