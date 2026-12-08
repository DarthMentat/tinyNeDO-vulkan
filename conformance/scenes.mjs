/**
 * Canonical conformance scenes.
 *
 * Every scene is built once (by `mesh.js`, the reference mesh builder) and
 * serialised to a scene pack, so all backends consume byte-identical meshes,
 * parameters and kernel inputs. Step parameters are spelled out in full here:
 * no backend default is allowed to leak into a conformance run.
 */
import { buildClothGrid, buildTetMesh } from "../mesh.js";

const BASE_PARAMS = {
  substeps: 2,
  iterations: 8,
  dt: 1 / 60,
  gravity: 9.81,
  damping: 0.3,
  mu: 30.0,
  ka: 30.0,
  warp_scale: 1.0,
  weft_scale: 1.0,
  wind: [0, 0, 0],
  wind_drag: 0.0,
  wind_lift: 0.0,
  floor_y: 0.0,
  contact_r: 0.012,
  contact_k: 1.8e4,
  sdf_k: 5.0e4,
  friction: 0.35,
  query_radius: 0.036,
  sphere: [0, -10, 0, 0], // xyz, radius (0 => no sphere)
  sphere_vel: [0, 0, 0],
  ee_enabled: 0,
};

function tetCube(n, side, center) {
  const pos = [];
  for (let k = 0; k <= n; k++) {
    for (let j = 0; j <= n; j++) {
      for (let i = 0; i <= n; i++) {
        pos.push(
          center[0] + (i / n - 0.5) * side,
          center[1] + (j / n - 0.5) * side,
          center[2] + (k / n - 0.5) * side,
        );
      }
    }
  }
  const id = (i, j, k) => (k * (n + 1) + j) * (n + 1) + i;
  const tets = [];
  for (let k = 0; k < n; k++) {
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const c = [
          id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
          id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1),
        ];
        // Kuhn split: six tets around the 0-6 diagonal, conforming across cells.
        for (const [a, b] of [[1, 2], [2, 3], [3, 7], [7, 4], [4, 5], [5, 1]]) {
          tets.push(c[0], c[a], c[b], c[6]);
        }
      }
    }
  }
  return { pos: new Float32Array(pos), tets: new Uint32Array(tets) };
}

export const SCENES = [
  {
    id: "cloth_hang",
    about: "25x25 sheet pinned along its top edge, gravity plus cross wind. No colliders.",
    frames: 30,
    checkpoints: [1, 10, 30],
    build: () => {
      const top = 1.2;
      return buildClothGrid(25, 25, 0.8, 0.8, {
        origin: [0, top, 0],
        plane: "xy",
        pinMask: (x, y) => y > top - 1e-5,
      });
    },
    params: { ...BASE_PARAMS, wind: [1.5, 0.0, -3.0], wind_drag: 0.24, wind_lift: 0.12 },
  },
  {
    id: "cloth_sphere",
    about: "25x25 sheet dropped flat onto a sphere and the floor. Analytic SDF contact plus VT/EE self-contact.",
    frames: 45,
    checkpoints: [1, 15, 30, 45],
    build: () => buildClothGrid(25, 25, 0.8, 0.8, { origin: [0, 0.55, 0], plane: "xz" }),
    params: { ...BASE_PARAMS, sphere: [0, 0.3, 0, 0.18], ee_enabled: 1 },
  },
  {
    id: "jelly_tet",
    about: "4x4x4-cell Neo-Hookean cube (384 tets) dropped onto the floor.",
    frames: 40,
    checkpoints: [1, 20, 40],
    build: () => {
      const { pos, tets } = tetCube(4, 0.24, [0, 0.34, 0]);
      return buildTetMesh(pos, tets, { youngModulus: 5000.0, poisson: 0.36 });
    },
    params: { ...BASE_PARAMS },
  },
];

/** Deterministic synthetic inputs for the two kernel-level tests. */
export function kernelInputs(mesh) {
  const N = mesh.positions.length / 4;
  const gradIn = new Float32Array(N * 4);
  const lastGrad = new Float32Array(N * 4);
  const lastUpdate = new Float32Array(N * 4);
  const posPerturbed = new Float32Array(mesh.positions);
  for (let i = 0; i < N; i++) {
    gradIn[i * 4 + 0] = Math.sin(i * 0.13) * 2.5;
    gradIn[i * 4 + 1] = Math.cos(i * 0.29) * 2.5;
    gradIn[i * 4 + 2] = Math.sin(i * 0.47) * 2.5;
    gradIn[i * 4 + 3] = mesh.pinned[i];
    lastGrad[i * 4 + 0] = Math.cos(i * 0.17) * 1.1;
    lastUpdate[i * 4 + 1] = Math.sin(i * 0.23) * 0.002;
    posPerturbed[i * 4 + 0] += Math.sin(i * 1.7 + 0.3) * 0.004;
    posPerturbed[i * 4 + 1] += Math.cos(i * 2.3) * 0.004;
    posPerturbed[i * 4 + 2] += Math.sin(i * 3.1 + 1.1) * 0.004;
  }
  const ls = Math.log(1e-4);
  return { gradIn, lastGrad, lastUpdate, posPerturbed, logScaleIn: new Float32Array([ls, ls, ls]) };
}
