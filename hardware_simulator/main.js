import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";

const canvas = document.querySelector("#scene");
const sceneFrame = document.querySelector(".scene-frame");

const distanceValue = document.querySelector("#distanceValue");
const captureState = document.querySelector("#captureState");
const frameCountValue = document.querySelector("#frameCount");
const brightnessValue = document.querySelector("#brightnessValue");
const sphereValue = document.querySelector("#sphereValue");
const cylinderValue = document.querySelector("#cylinderValue");
const seValue = document.querySelector("#seValue");
const referralValue = document.querySelector("#referralValue");
const referralMetric = document.querySelector(".metric.referral");

const captureButton = document.querySelector("#captureButton");
const irToggle = document.querySelector("#irToggle");
const labelsToggle = document.querySelector("#labelsToggle");
const distanceSlider = document.querySelector("#distanceSlider");
const resetViewButton = document.querySelector("#resetView");

const state = {
  capturing: false,
  complete: false,
  irEnabled: true,
  labelsEnabled: true,
  workingDistanceCm: Number(distanceSlider.value),
  frameCount: 0,
  pupilBrightness: 42,
  sphere: null,
  cylinder: null,
  captureAccumulator: 0,
};

const selectedFrameTarget = 10;
const worldCmScale = 0.085;
const lensPosition = new THREE.Vector3(0, 0.12, 0.42);
const ledPosition = new THREE.Vector3(0.62, 0.12, 0.45);
const tofPosition = new THREE.Vector3(-0.7, 0.12, 0.45);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1114);
scene.fog = new THREE.Fog(0x0d1114, 6, 11);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.className = "label-layer";
sceneFrame.appendChild(labelRenderer.domElement);

const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
camera.position.set(3.4, 2.3, 4.8);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 2.5;
controls.maxDistance = 9;
controls.target.set(0, 0.05, 0.9);

const ambient = new THREE.HemisphereLight(0xe8fff9, 0x17212a, 1.5);
scene.add(ambient);

const keyLight = new THREE.DirectionalLight(0xffffff, 3.2);
keyLight.position.set(3.5, 4, 2.2);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const fillLight = new THREE.PointLight(0x29b6a8, 1.5, 6);
fillLight.position.set(-2.5, 1.5, 2.5);
scene.add(fillLight);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(9, 9),
  new THREE.MeshStandardMaterial({ color: 0x11181c, roughness: 0.82, metalness: 0.08 })
);
floor.rotation.x = -Math.PI / 2;
floor.position.y = -0.78;
floor.receiveShadow = true;
scene.add(floor);

const grid = new THREE.GridHelper(8, 16, 0x34535a, 0x1b2a2f);
grid.position.y = -0.775;
scene.add(grid);

const deviceGroup = new THREE.Group();
scene.add(deviceGroup);

const labels = [];
const eyeTarget = new THREE.Group();
let cameraCone;
let irBeam;
let tofLine;

function createBox(name, size, position, color, roughness = 0.65) {
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(size.x, size.y, size.z),
    new THREE.MeshStandardMaterial({ color, roughness, metalness: 0.08 })
  );
  mesh.name = name;
  mesh.position.copy(position);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function createCylinder(name, radiusTop, radiusBottom, height, color, position, rotation = new THREE.Euler()) {
  const mesh = new THREE.Mesh(
    new THREE.CylinderGeometry(radiusTop, radiusBottom, height, 48),
    new THREE.MeshStandardMaterial({ color, roughness: 0.42, metalness: 0.18 })
  );
  mesh.name = name;
  mesh.position.copy(position);
  mesh.rotation.copy(rotation);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function addLabel(text, position, parent = scene) {
  const element = document.createElement("div");
  element.className = "scene-label";
  element.textContent = text;

  const label = new CSS2DObject(element);
  label.position.copy(position);
  parent.add(label);
  labels.push(label);
  return label;
}

function addDevice() {
  const housing = createBox(
    "Fixed housing",
    new THREE.Vector3(2.35, 1.35, 0.56),
    new THREE.Vector3(0, 0, 0),
    0x253039
  );
  deviceGroup.add(housing);

  const frontPlate = createBox(
    "Sensor face plate",
    new THREE.Vector3(2.1, 1.02, 0.08),
    new THREE.Vector3(0, 0.02, 0.34),
    0x36444d
  );
  deviceGroup.add(frontPlate);

  const raspberryPi = createBox(
    "Raspberry Pi enclosure",
    new THREE.Vector3(1.22, 0.72, 0.18),
    new THREE.Vector3(0, -0.05, -0.08),
    0x1f8c62
  );
  deviceGroup.add(raspberryPi);

  const gpioStrip = createBox(
    "GPIO header strip",
    new THREE.Vector3(0.88, 0.07, 0.05),
    new THREE.Vector3(0, 0.34, 0.04),
    0x111111
  );
  deviceGroup.add(gpioStrip);

  const lensHousing = createCylinder(
    "NoIR camera lens",
    0.2,
    0.23,
    0.24,
    0x0b0c0e,
    lensPosition.clone(),
    new THREE.Euler(Math.PI / 2, 0, 0)
  );
  deviceGroup.add(lensHousing);

  const lensGlass = createCylinder(
    "NoIR lens glass",
    0.145,
    0.145,
    0.025,
    0x152f3d,
    lensPosition.clone().add(new THREE.Vector3(0, 0, 0.135)),
    new THREE.Euler(Math.PI / 2, 0, 0)
  );
  deviceGroup.add(lensGlass);

  const bandpassFilter = createCylinder(
    "Bandpass filter",
    0.255,
    0.255,
    0.035,
    0x24373d,
    lensPosition.clone().add(new THREE.Vector3(0, 0, 0.23)),
    new THREE.Euler(Math.PI / 2, 0, 0)
  );
  bandpassFilter.material.transparent = true;
  bandpassFilter.material.opacity = 0.62;
  deviceGroup.add(bandpassFilter);

  const irLed = createCylinder(
    "850 nm IR LED",
    0.13,
    0.16,
    0.16,
    0xff8c35,
    ledPosition.clone(),
    new THREE.Euler(Math.PI / 2, 0, 0)
  );
  deviceGroup.add(irLed);

  const tofSensor = createBox(
    "VL53L0X ToF sensor",
    new THREE.Vector3(0.34, 0.26, 0.08),
    tofPosition.clone(),
    0x2d5d9f
  );
  deviceGroup.add(tofSensor);

  const tofLens = createCylinder(
    "ToF sensor aperture",
    0.055,
    0.055,
    0.02,
    0x101214,
    tofPosition.clone().add(new THREE.Vector3(0, 0, 0.055)),
    new THREE.Euler(Math.PI / 2, 0, 0)
  );
  deviceGroup.add(tofLens);

  addLabel("Fixed housing", new THREE.Vector3(-1.28, 0.85, 0.12), deviceGroup);
  addLabel("Raspberry Pi enclosure", new THREE.Vector3(0, -0.58, 0.18), deviceGroup);
  addLabel("NoIR camera lens", new THREE.Vector3(0.28, 0.58, 0.84), deviceGroup);
  addLabel("850 nm IR LED", new THREE.Vector3(0.85, 0.48, 0.68), deviceGroup);
  addLabel("VL53L0X ToF sensor", new THREE.Vector3(-1.08, 0.68, 0.78), deviceGroup);
  addLabel("Bandpass filter", new THREE.Vector3(-0.55, 0.52, 1.04), deviceGroup);
}

function addEyeTarget() {
  const sclera = new THREE.Mesh(
    new THREE.SphereGeometry(0.34, 48, 32),
    new THREE.MeshStandardMaterial({ color: 0xf1f4ed, roughness: 0.42, metalness: 0.02 })
  );
  sclera.castShadow = true;
  sclera.receiveShadow = true;
  eyeTarget.add(sclera);

  const iris = createCylinder(
    "Eye target iris",
    0.12,
    0.12,
    0.022,
    0x2aa884,
    new THREE.Vector3(0, 0, -0.325),
    new THREE.Euler(Math.PI / 2, 0, 0)
  );
  eyeTarget.add(iris);

  const pupil = createCylinder(
    "Eye target pupil",
    0.055,
    0.055,
    0.03,
    0x050607,
    new THREE.Vector3(0, 0, -0.345),
    new THREE.Euler(Math.PI / 2, 0, 0)
  );
  eyeTarget.add(pupil);

  const brow = new THREE.Mesh(
    new THREE.TorusGeometry(0.33, 0.017, 12, 64, Math.PI),
    new THREE.MeshStandardMaterial({ color: 0x8f7560, roughness: 0.7 })
  );
  brow.rotation.set(0, 0, Math.PI);
  brow.position.set(0, 0.02, -0.36);
  eyeTarget.add(brow);

  scene.add(eyeTarget);
  addLabel("Eye target", new THREE.Vector3(-0.45, 0.68, -0.32), eyeTarget);
}

function createCameraCone(distance) {
  const length = Math.max(distance - lensPosition.z - 0.25, 0.4);
  const radius = 0.38 + length * 0.18;
  const geometry = new THREE.ConeGeometry(radius, length, 64, 1, true);
  const material = new THREE.MeshBasicMaterial({
    color: 0x29b6a8,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const cone = new THREE.Mesh(geometry, material);
  cone.name = "cameraCone";
  cone.rotation.x = -Math.PI / 2;
  cone.position.set(lensPosition.x, lensPosition.y, lensPosition.z + length / 2);
  return cone;
}

function createIrBeam(distance) {
  const length = Math.max(distance - ledPosition.z - 0.22, 0.4);
  const geometry = new THREE.ConeGeometry(0.28 + length * 0.08, length, 48, 1, true);
  const material = new THREE.MeshBasicMaterial({
    color: 0xffa640,
    transparent: true,
    opacity: 0.22,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const beam = new THREE.Mesh(geometry, material);
  beam.name = "irBeam";
  beam.rotation.x = -Math.PI / 2;
  beam.rotation.z = 0.12;
  beam.position.set(ledPosition.x - 0.08, ledPosition.y, ledPosition.z + length / 2);
  beam.visible = state.irEnabled;
  return beam;
}

function createTofLine(distance) {
  const geometry = new THREE.BufferGeometry().setFromPoints([
    tofPosition,
    new THREE.Vector3(0, 0, distance - 0.33),
  ]);
  const material = new THREE.LineDashedMaterial({
    color: 0x7bd88f,
    dashSize: 0.08,
    gapSize: 0.05,
    transparent: true,
    opacity: 0.75,
  });
  const line = new THREE.Line(geometry, material);
  line.name = "tofDistanceLine";
  line.computeLineDistances();
  return line;
}

function distanceToWorld() {
  return state.workingDistanceCm * worldCmScale + 0.65;
}

function updateSceneForDistance() {
  const eyeZ = distanceToWorld();
  eyeTarget.position.set(0, 0.08, eyeZ);

  if (cameraCone) {
    scene.remove(cameraCone);
    cameraCone.geometry.dispose();
    cameraCone.material.dispose();
  }

  if (irBeam) {
    scene.remove(irBeam);
    irBeam.geometry.dispose();
    irBeam.material.dispose();
  }

  if (tofLine) {
    scene.remove(tofLine);
    tofLine.geometry.dispose();
    tofLine.material.dispose();
  }

  cameraCone = createCameraCone(eyeZ);
  irBeam = createIrBeam(eyeZ);
  tofLine = createTofLine(eyeZ);
  scene.add(cameraCone, irBeam, tofLine);
}

function formatDiopter(value) {
  if (value === null || Number.isNaN(value)) {
    return "-- D";
  }

  return `${value >= 0 ? "+" : ""}${value.toFixed(2)} D`;
}

function sphericalEquivalent(sphere, cylinder) {
  if (sphere === null || cylinder === null) {
    return null;
  }

  return sphere + cylinder / 2;
}

function updatePredictions(progress) {
  const brightnessOffset = (state.pupilBrightness - 50) / 80;
  const distanceOffset = (state.workingDistanceCm - 12) / 12;
  state.sphere = -1.1 + brightnessOffset - distanceOffset * 0.45 + progress * 0.2;
  state.cylinder = -0.45 - Math.abs(Math.sin(progress * Math.PI)) * 0.35;
}

function updateDashboard() {
  const sphericalEquivalentValue = sphericalEquivalent(state.sphere, state.cylinder);
  const hasPrediction = sphericalEquivalentValue !== null;

  distanceValue.textContent = `${state.workingDistanceCm.toFixed(1)} cm`;
  captureState.textContent = state.capturing ? "Capturing" : state.complete ? "Complete" : "Ready";
  frameCountValue.textContent = `${state.frameCount} / ${selectedFrameTarget}`;
  brightnessValue.textContent = `${Math.round(state.pupilBrightness)}%`;
  sphereValue.textContent = formatDiopter(state.sphere);
  cylinderValue.textContent = formatDiopter(state.cylinder);
  seValue.textContent = formatDiopter(sphericalEquivalentValue);

  referralMetric.classList.remove("is-alert", "is-clear");
  if (!hasPrediction) {
    referralValue.textContent = "Awaiting capture";
  } else if (Math.abs(state.sphere) > 0.5 || Math.abs(state.cylinder) > 0.5) {
    referralValue.textContent = "Referral suggested";
    referralMetric.classList.add("is-alert");
  } else {
    referralValue.textContent = "Screening clear";
    referralMetric.classList.add("is-clear");
  }
}

function setLabelsVisible(visible) {
  state.labelsEnabled = visible;
  labelRenderer.domElement.style.display = visible ? "block" : "none";
}

function setIrVisible(visible) {
  state.irEnabled = visible;
  if (irBeam) {
    irBeam.visible = visible;
  }
}

function resetCameraView() {
  camera.position.set(3.4, 2.3, 4.8);
  controls.target.set(0, 0.05, 0.9);
  controls.update();
}

function resetCapture() {
  state.frameCount = 0;
  state.pupilBrightness = 42;
  state.sphere = null;
  state.cylinder = null;
  state.captureAccumulator = 0;
  state.complete = false;
}

function startCapture() {
  resetCapture();
  state.capturing = true;
  captureButton.textContent = "Stop Capture";
  updateDashboard();
}

function stopCapture() {
  state.capturing = false;
  captureButton.textContent = "Start Capture";
  updateDashboard();
}

function finishCapture() {
  state.capturing = false;
  state.complete = true;
  captureButton.textContent = "Start Capture";
  updateDashboard();
}

function bindControls() {
  captureButton.addEventListener("click", () => {
    if (state.capturing) {
      stopCapture();
    } else {
      startCapture();
    }
  });

  irToggle.addEventListener("change", () => {
    setIrVisible(irToggle.checked);
  });

  labelsToggle.addEventListener("change", () => {
    setLabelsVisible(labelsToggle.checked);
  });

  distanceSlider.addEventListener("input", () => {
    state.workingDistanceCm = Number(distanceSlider.value);
    updateSceneForDistance();
    if (state.complete) {
      updatePredictions(1);
    }
    updateDashboard();
  });

  resetViewButton.addEventListener("click", resetCameraView);
}

function resizeRenderer() {
  const width = sceneFrame.clientWidth;
  const height = sceneFrame.clientHeight;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
  labelRenderer.setSize(width, height);
}

const clock = new THREE.Clock();

function animate() {
  const delta = clock.getDelta();
  const elapsed = clock.elapsedTime;

  if (state.capturing) {
    state.captureAccumulator += delta * 3.2;
    const nextFrameCount = Math.min(selectedFrameTarget, Math.floor(state.captureAccumulator));

    if (nextFrameCount !== state.frameCount) {
      state.frameCount = nextFrameCount;
      const progress = state.frameCount / selectedFrameTarget;
      state.pupilBrightness = 44 + Math.sin(progress * Math.PI * 1.7) * 13 + progress * 9;
      updatePredictions(progress);
      updateDashboard();
    }

    if (state.frameCount >= selectedFrameTarget) {
      finishCapture();
    }
  }

  if (irBeam && state.irEnabled) {
    irBeam.material.opacity = 0.18 + Math.sin(elapsed * 5) * 0.04;
  }

  if (cameraCone) {
    cameraCone.material.opacity = 0.13 + Math.sin(elapsed * 2) * 0.025;
  }

  eyeTarget.rotation.y = Math.sin(elapsed * 0.7) * 0.05;
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
  requestAnimationFrame(animate);
}

addDevice();
addEyeTarget();
updateSceneForDistance();
bindControls();
setLabelsVisible(state.labelsEnabled);
updateDashboard();
resizeRenderer();
resetCameraView();
window.addEventListener("resize", resizeRenderer);
animate();
