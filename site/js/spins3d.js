// Module B in the browser: classical O(3) spins (unit 3D vectors) on an L x L periodic lattice with
// the same Hamiltonian as the research code (nn, nnn, biquadratic and 4-spin plaquette terms),
// simulated with single-spin Metropolis and drawn with three.js. A random global rotation applies
// the same rotation R to every spin: every S_i . S_j is unchanged, so the exact energy is unchanged.
// "three" and "three/addons/" are resolved by the import map in index.html (pinned to 0.170.0).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { exactEnergy, localEnergy } from "./heisenberg_models.js";

export class Heisenberg {
  constructor(L, couplings) {
    this.L = L; this.N = L * L; this.c = couplings;
    this.S = new Float64Array(3 * this.N);
    this.T = 1.5; this.step = 0.6; this.sweeps = 0;
    this.randomize();
  }
  randomize() {
    for (let k = 0; k < this.N; k++) this.setSpin(k, randomUnit());
    this.sweeps = 0;
  }
  load(flat) { this.S.set(flat); this.sweeps = 0; }
  setSpin(k, v) { this.S[3 * k] = v[0]; this.S[3 * k + 1] = v[1]; this.S[3 * k + 2] = v[2]; }
  spin(k) { return [this.S[3 * k], this.S[3 * k + 1], this.S[3 * k + 2]]; }
  energy() { return exactEnergy(this.S, this.L, this.c); }
  sweep() {
    let acc = 0;
    for (let n = 0; n < this.N; n++) {
      const k = (Math.random() * this.N) | 0;
      const old = this.spin(k);
      const e0 = localEnergy(this.S, this.L, k, this.c);
      this.setSpin(k, normalize(old.map((v) => v + this.step * gauss())));
      const dE = localEnergy(this.S, this.L, k, this.c) - e0;
      if (dE <= 0 || Math.random() < Math.exp(-dE / this.T)) acc++;
      else this.setSpin(k, old);
    }
    // tune the step size towards ~40% acceptance during the first 200 sweeps only, then freeze it
    if (this.sweeps++ < 200) this.step = Math.min(2.5, Math.max(0.05, this.step * (acc / this.N > 0.4 ? 1.05 : 0.95)));
    return acc / this.N;
  }
}

// ---- small linear-algebra helpers --------------------------------------------------------
const normalize = (v) => { const n = Math.hypot(v[0], v[1], v[2]); return [v[0] / n, v[1] / n, v[2] / n]; };
function gauss() { let u = 0; while (u === 0) u = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random()); }
function randomUnit() { return normalize([gauss(), gauss(), gauss()]); }
/** Uniformly random rotation matrix (row-major 3x3) from a random unit quaternion. */
export function randomRotation() {
  const q = new THREE.Quaternion().random();
  const m = new THREE.Matrix4().makeRotationFromQuaternion(q).elements; // column-major 4x4
  return { quat: q, R: [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]] };
}

/** Rotation matrix for the fraction t in [0, 1] of the way from the identity to quaternion q. */
export function rotationAt(q, t) {
  const qt = new THREE.Quaternion().slerpQuaternions(new THREE.Quaternion(), q, t);
  const m = new THREE.Matrix4().makeRotationFromQuaternion(qt).elements;
  return [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]];
}

// ---- three.js view -----------------------------------------------------------------------
export class SpinView {
  constructor(container, model) {
    this.model = model;
    const w = container.clientWidth, h = container.clientHeight;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    this.renderer.setSize(w, h);
    container.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, w / h, 0.1, 200);
    const L = model.L;
    this.camera.position.set(L * 0.9, L * 1.05, L * 1.25);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.enableZoom = false;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.6;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(5, 12, 8); this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x9fc5ff, 0.6); rim.position.set(-8, 4, -6); this.scene.add(rim);

    // lattice plate
    const plate = new THREE.Mesh(new THREE.BoxGeometry(L + 0.4, 0.08, L + 0.4),
      new THREE.MeshStandardMaterial({ color: 0x1b2230, roughness: 0.9 }));
    plate.position.y = -0.62; this.scene.add(plate);
    const grid = new THREE.GridHelper(L, L, 0x3a4660, 0x2a3346); grid.position.y = -0.57; this.scene.add(grid);

    // one instanced shaft + head per spin
    const shaft = new THREE.CylinderGeometry(0.06, 0.06, 0.62, 10); shaft.translate(0, -0.05, 0);
    const head = new THREE.ConeGeometry(0.17, 0.32, 14); head.translate(0, 0.42, 0);
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.1 });
    this.shafts = new THREE.InstancedMesh(shaft, mat, model.N);
    this.heads = new THREE.InstancedMesh(head, mat, model.N);
    this.scene.add(this.shafts, this.heads);
    this.tmp = new THREE.Object3D(); this.up = new THREE.Vector3(0, 1, 0); this.col = new THREE.Color();
    this.resize = () => {
      const W = container.clientWidth, H = container.clientHeight;
      this.renderer.setSize(W, H); this.camera.aspect = W / H; this.camera.updateProjectionMatrix();
    };
    new ResizeObserver(this.resize).observe(container);
    this.update();
  }

  /** Colour encodes the z-component (diverging: blue = down, grey = in-plane, orange = up). */
  update() {
    const { model, tmp } = this, L = model.L;
    const down = new THREE.Color("#338ced"), mid = new THREE.Color("#c9ced8"), upc = new THREE.Color("#f47230");
    for (let k = 0; k < model.N; k++) {
      const [sx, sy, sz] = model.spin(k);
      const i = Math.floor(k / L), j = k % L;
      tmp.position.set(j - (L - 1) / 2, 0, i - (L - 1) / 2);
      // physics z-axis drawn as the scene's up (y) axis
      tmp.quaternion.setFromUnitVectors(this.up, new THREE.Vector3(sx, sz, sy));
      tmp.updateMatrix();
      this.shafts.setMatrixAt(k, tmp.matrix); this.heads.setMatrixAt(k, tmp.matrix);
      this.col.copy(mid).lerp(sz >= 0 ? upc : down, Math.abs(sz));
      this.shafts.setColorAt(k, this.col); this.heads.setColorAt(k, this.col);
    }
    for (const m of [this.shafts, this.heads]) { m.instanceMatrix.needsUpdate = true; m.instanceColor.needsUpdate = true; }
  }

  render() { this.controls.update(); this.renderer.render(this.scene, this.camera); }
}
