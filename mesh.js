/**
 * tinyNeDO Arbitrary Mesh & Multigrid Topology Builder
 * ====================================================
 * Converts ANY indexed triangle mesh (glTF / THREE.BufferGeometry / OBJ) or
 * volumetric tetrahedral mesh into `TinyNedoMeshData`:
 *   - Local tangent-frame 2x2 rest Dm^-1 & rest area per triangle (curved 3D safe)
 *   - Unique interior dihedral hinges + bending weights
 *   - Unique surface edges for EE self-contact
 *   - Fine 1-ring CSR adjacency (with self-loops)
 *   - Topology-agnostic 2-level V-cycle coarse cluster graph (~16 verts/cluster)
 */

/**
 * Build a balanced ~16-vertex coarse cluster partition + coarse CSR adjacency
 * on ANY mesh graph (grids, arbitrary garments, volumetric tets).
 */
export function buildCoarseGraph(numVerts, csrRowPtr, csrNeighbors, targetSize = 16) {
  const clusterId = new Uint32Array(numVerts);
  clusterId.fill(0xffffffff);
  const clusterSizes = [];
  const queue = new Int32Array(numVerts);

  for (let seed = 0; seed < numVerts; seed++) {
    if (clusterId[seed] !== 0xffffffff) continue;
    const cid = clusterSizes.length;
    let qh = 0, qt = 0;
    clusterId[seed] = cid;
    queue[qt++] = seed;
    let sz = 1;

    while (qh < qt && sz < targetSize) {
      const u = queue[qh++];
      const s = csrRowPtr[u], e = csrRowPtr[u + 1];
      for (let k = s; k < e && sz < targetSize; k++) {
        const nb = csrNeighbors[k];
        if (clusterId[nb] === 0xffffffff) {
          clusterId[nb] = cid;
          queue[qt++] = nb;
          sz++;
        }
      }
    }
    clusterSizes.push(sz);
  }

  const C = clusterSizes.length;
  const clusterInvSize = new Float32Array(C);
  for (let c = 0; c < C; c++) clusterInvSize[c] = 1.0 / Math.max(clusterSizes[c], 1);

  const coarseSets = Array.from({ length: C }, (_, c) => new Set([c]));
  for (let u = 0; u < numVerts; u++) {
    const cu = clusterId[u];
    for (let k = csrRowPtr[u]; k < csrRowPtr[u + 1]; k++) {
      const cv = clusterId[csrNeighbors[k]];
      coarseSets[cu].add(cv);
      coarseSets[cv].add(cu);
    }
  }

  const coarseRowPtr = new Uint32Array(C + 1);
  const coarseNbrList = [];
  for (let c = 0; c < C; c++) {
    coarseRowPtr[c] = coarseNbrList.length;
    const arr = Array.from(coarseSets[c]).sort((a, b) => a - b);
    for (const nb of arr) coarseNbrList.push(nb);
  }
  coarseRowPtr[C] = coarseNbrList.length;

  return {
    numClusters: C,
    clusterId,
    clusterInvSize,
    coarseRowPtr,
    coarseNeighbors: new Uint32Array(coarseNbrList),
  };
}

function buildCsrFromEdges(numVerts, adjSets) {
  const csrRowPtr = new Uint32Array(numVerts + 1);
  const csrNbrs = [];
  for (let i = 0; i < numVerts; i++) {
    csrRowPtr[i] = csrNbrs.length;
    adjSets[i].add(i);
    const arr = Array.from(adjSets[i]).sort((a, b) => a - b);
    for (const nb of arr) csrNbrs.push(nb);
  }
  csrRowPtr[numVerts] = csrNbrs.length;
  return { csrRowPtr, csrNeighbors: new Uint32Array(csrNbrs) };
}

/**
 * Convert ANY indexed triangle mesh (flat or curved 3D) into `TinyNedoMeshData`.
 *
 * @param {Float32Array|number[]} rawPositions Flat [x0,y0,z0, x1,y1,z1, ...] (length 3*N)
 * @param {Uint32Array|Uint16Array|number[]} rawIndices Flat triangle indices (length 3*F)
 * @param {object} [opts]
 * @param {number} [opts.density=0.28] Mass per m^2 (kg/m^2)
 * @param {number} [opts.kb=1.2e-4] Dihedral bending stiffness
 * @param {number} [opts.layerId=0] Layer ID for same-layer rest-pose exclusion
 * @param {Uint8Array|Float32Array|((x:number,y:number,z:number,i:number)=>boolean)} [opts.pinMask]
 * @param {number} [opts.clusterSize=16] Target vertices per V-cycle coarse cluster
 */
export function buildClothFromIndexedMesh(rawPositions, rawIndices, opts = {}) {
  const N = Math.floor(rawPositions.length / 3);
  const F = Math.floor(rawIndices.length / 3);
  const density = opts.density ?? 0.28;
  const kb = opts.kb ?? 1.2e-4;
  const layerId = opts.layerId ?? 0;
  const clusterSize = opts.clusterSize ?? 16;

  const positions = new Float32Array(N * 4);
  const restPos = new Float32Array(N * 4);
  const pinned = new Float32Array(N);
  const massAcc = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const x = rawPositions[i * 3 + 0];
    const y = rawPositions[i * 3 + 1];
    const z = rawPositions[i * 3 + 2];
    positions[i * 4 + 0] = x;
    positions[i * 4 + 1] = y;
    positions[i * 4 + 2] = z;
    restPos[i * 4 + 0] = x;
    restPos[i * 4 + 1] = y;
    restPos[i * 4 + 2] = z;
    restPos[i * 4 + 3] = layerId;
    if (typeof opts.pinMask === "function") {
      pinned[i] = opts.pinMask(x, y, z, i) ? 1.0 : 0.0;
    } else if (opts.pinMask) {
      pinned[i] = opts.pinMask[i] > 0.5 ? 1.0 : 0.0;
    }
  }

  const faces = new Uint32Array(F * 4);
  const faceDmInv = new Float32Array(F * 4);
  const faceArea = new Float32Array(F);
  const adjSets = Array.from({ length: N }, () => new Set());
  // edgeKey -> [{ opp, area, vA, vB }]
  const edgeMap = new Map();
  let edgeLenSum = 0, edgeLenCount = 0;

  for (let fi = 0; fi < F; fi++) {
    const i0 = rawIndices[fi * 3 + 0];
    const i1 = rawIndices[fi * 3 + 1];
    const i2 = rawIndices[fi * 3 + 2];
    faces[fi * 4 + 0] = i0;
    faces[fi * 4 + 1] = i1;
    faces[fi * 4 + 2] = i2;
    faces[fi * 4 + 3] = 0;

    const ax = rawPositions[i1 * 3 + 0] - rawPositions[i0 * 3 + 0];
    const ay = rawPositions[i1 * 3 + 1] - rawPositions[i0 * 3 + 1];
    const az = rawPositions[i1 * 3 + 2] - rawPositions[i0 * 3 + 2];
    const bx = rawPositions[i2 * 3 + 0] - rawPositions[i0 * 3 + 0];
    const by = rawPositions[i2 * 3 + 1] - rawPositions[i0 * 3 + 1];
    const bz = rawPositions[i2 * 3 + 2] - rawPositions[i0 * 3 + 2];

    // Local orthonormal tangent basis (e1 along edge01, e2 orthogonal in triangle plane)
    const l1 = Math.hypot(ax, ay, az);
    const invL1 = l1 > 1e-9 ? 1.0 / l1 : 0.0;
    const u1x = ax * invL1, u1y = ay * invL1, u1z = az * invL1;
    const proj = bx * u1x + by * u1y + bz * u1z;
    const rx = bx - proj * u1x, ry = by - proj * u1y, rz = bz - proj * u1z;
    const h = Math.hypot(rx, ry, rz);
    const area = 0.5 * l1 * h;
    faceArea[fi] = area;

    // Dm = [[l1, proj], [0, h]] -> Dm^-1 = [[1/l1, -proj/(l1*h)], [0, 1/h]]
    // Stored as (dm00, dm10, dm01, dm11) matching shader: f0 = a*dm.x + b*dm.y, f1 = a*dm.z + b*dm.w
    if (l1 > 1e-8 && h > 1e-8) {
      faceDmInv[fi * 4 + 0] = 1.0 / l1;
      faceDmInv[fi * 4 + 1] = 0.0;
      faceDmInv[fi * 4 + 2] = -proj / (l1 * h);
      faceDmInv[fi * 4 + 3] = 1.0 / h;
    }

    const triMass = (density * area) / 3.0;
    massAcc[i0] += triMass;
    massAcc[i1] += triMass;
    massAcc[i2] += triMass;

    const pairs = [
      [i0, i1, i2],
      [i1, i2, i0],
      [i2, i0, i1],
    ];
    for (const [u, v, opp] of pairs) {
      adjSets[u].add(v);
      adjSets[v].add(u);
      const lo = u < v ? u : v;
      const hi = u < v ? v : u;
      const key = lo * N + hi;
      let list = edgeMap.get(key);
      if (!list) {
        list = [];
        edgeMap.set(key, list);
        const dx = rawPositions[hi * 3 + 0] - rawPositions[lo * 3 + 0];
        const dy = rawPositions[hi * 3 + 1] - rawPositions[lo * 3 + 1];
        const dz = rawPositions[hi * 3 + 2] - rawPositions[lo * 3 + 2];
        edgeLenSum += Math.hypot(dx, dy, dz);
        edgeLenCount++;
      }
      list.push({ opp, area, lo, hi });
    }
  }

  let avgMass = 0;
  for (let i = 0; i < N; i++) avgMass += massAcc[i];
  avgMass = Math.max(avgMass / Math.max(N, 1), 1e-4);
  for (let i = 0; i < N; i++) {
    positions[i * 4 + 3] = Math.max(massAcc[i], avgMass * 0.2);
  }

  const edgesArr = [];
  const hingesArr = [];
  const hingeWArr = [];
  for (const list of edgeMap.values()) {
    const { lo, hi } = list[0];
    edgesArr.push(lo, hi);
    if (list.length === 2) {
      const e0 = list[0], e1 = list[1];
      const dx = rawPositions[hi * 3 + 0] - rawPositions[lo * 3 + 0];
      const dy = rawPositions[hi * 3 + 1] - rawPositions[lo * 3 + 1];
      const dz = rawPositions[hi * 3 + 2] - rawPositions[lo * 3 + 2];
      const elen2 = dx * dx + dy * dy + dz * dz;
      const w = kb * (3.0 * elen2) / Math.max(e0.area + e1.area, 1e-8);
      hingesArr.push(e0.opp, e1.opp, lo, hi);
      hingeWArr.push(w);
    }
  }

  const { csrRowPtr, csrNeighbors } = buildCsrFromEdges(N, adjSets);
  const coarse = buildCoarseGraph(N, csrRowPtr, csrNeighbors, clusterSize);
  const avgEdge = edgeLenCount > 0 ? edgeLenSum / edgeLenCount : 0.04;

  return {
    positions,
    restPos,
    restExclR2: (avgEdge * 2.35) ** 2,
    pinned,
    faces,
    faceDmInv,
    faceArea,
    hinges: new Uint32Array(hingesArr),
    hingeWeight: new Float32Array(hingeWArr),
    edges: new Uint32Array(edgesArr),
    csrRowPtr,
    csrNeighbors,
    clusterId: coarse.clusterId,
    clusterInvSize: coarse.clusterInvSize,
    coarseRowPtr: coarse.coarseRowPtr,
    coarseNeighbors: coarse.coarseNeighbors,
    avgEdge,
  };
}

/**
 * Convenience builder for a rectangular cloth grid (e.g. flag, cape, drape).
 */
export function buildClothGrid(nx, ny, width, height, opts = {}) {
  const N = nx * ny;
  const rawPos = new Float32Array(N * 3);
  const origin = opts.origin ?? [0, 1.0, 0];
  const plane = opts.plane ?? "xy"; // "xy" vertical hanging or "xz" horizontal
  for (let j = 0; j < ny; j++) {
    const v = ny > 1 ? j / (ny - 1) : 0;
    for (let i = 0; i < nx; i++) {
      const u = nx > 1 ? i / (nx - 1) : 0;
      const idx = (j * nx + i) * 3;
      if (plane === "xz") {
        rawPos[idx + 0] = origin[0] + (u - 0.5) * width;
        rawPos[idx + 1] = origin[1];
        rawPos[idx + 2] = origin[2] + (v - 0.5) * height;
      } else {
        rawPos[idx + 0] = origin[0] + (u - 0.5) * width;
        rawPos[idx + 1] = origin[1] - v * height;
        rawPos[idx + 2] = origin[2];
      }
    }
  }
  const indices = new Uint32Array((nx - 1) * (ny - 1) * 6);
  let p = 0;
  for (let j = 0; j < ny - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;
      indices[p++] = a; indices[p++] = c; indices[p++] = b;
      indices[p++] = b; indices[p++] = c; indices[p++] = d;
    }
  }
  return buildClothFromIndexedMesh(rawPos, indices, opts);
}

/**
 * Convert ANY volumetric tetrahedral mesh into `TinyNedoMeshData`.
 */
export function buildTetMesh(rawPositions, rawTets, opts = {}) {
  const N = Math.floor(rawPositions.length / 3);
  const T = Math.floor(rawTets.length / 4);
  const density = opts.density ?? 900.0;
  const nu = opts.poisson ?? 0.36;
  const youngFn = typeof opts.youngModulus === "function"
    ? opts.youngModulus
    : () => (opts.youngModulus ?? 5000.0);
  const layerId = opts.layerId ?? 10;

  const positions = new Float32Array(N * 4);
  const restPos = new Float32Array(N * 4);
  const pinned = new Float32Array(N);
  const massAcc = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const x = rawPositions[i * 3 + 0], y = rawPositions[i * 3 + 1], z = rawPositions[i * 3 + 2];
    positions[i * 4 + 0] = x; positions[i * 4 + 1] = y; positions[i * 4 + 2] = z;
    restPos[i * 4 + 0] = x; restPos[i * 4 + 1] = y; restPos[i * 4 + 2] = z; restPos[i * 4 + 3] = layerId;
    if (typeof opts.pinMask === "function") pinned[i] = opts.pinMask(x, y, z, i) ? 1.0 : 0.0;
    else if (opts.pinMask) pinned[i] = opts.pinMask[i] > 0.5 ? 1.0 : 0.0;
  }

  const tets = new Uint32Array(T * 4);
  const tetDmInv = new Float32Array(T * 12);
  const tetMat = new Float32Array(T * 4);
  const adjSets = Array.from({ length: N }, () => new Set());
  const faceCounts = new Map();

  for (let ti = 0; ti < T; ti++) {
    let i0 = rawTets[ti * 4 + 0], i1 = rawTets[ti * 4 + 1], i2 = rawTets[ti * 4 + 2], i3 = rawTets[ti * 4 + 3];
    const p0x = rawPositions[i0 * 3], p0y = rawPositions[i0 * 3 + 1], p0z = rawPositions[i0 * 3 + 2];
    let d1x = rawPositions[i1 * 3] - p0x, d1y = rawPositions[i1 * 3 + 1] - p0y, d1z = rawPositions[i1 * 3 + 2] - p0z;
    let d2x = rawPositions[i2 * 3] - p0x, d2y = rawPositions[i2 * 3 + 1] - p0y, d2z = rawPositions[i2 * 3 + 2] - p0z;
    let d3x = rawPositions[i3 * 3] - p0x, d3y = rawPositions[i3 * 3 + 1] - p0y, d3z = rawPositions[i3 * 3 + 2] - p0z;

    let det = d1x * (d2y * d3z - d2z * d3y) - d1y * (d2x * d3z - d2z * d3x) + d1z * (d2x * d3y - d2y * d3x);
    if (det < 0) {
      const tmp = i2; i2 = i3; i3 = tmp;
      [d2x, d3x] = [d3x, d2x]; [d2y, d3y] = [d3y, d2y]; [d2z, d3z] = [d3z, d2z];
      det = -det;
    }
    tets[ti * 4 + 0] = i0; tets[ti * 4 + 1] = i1; tets[ti * 4 + 2] = i2; tets[ti * 4 + 3] = i3;

    const vol = Math.max(det / 6.0, 1e-10);
    const invDet = 1.0 / Math.max(det, 1e-12);
    // Dm columns = (d1, d2, d3); rows of Dm^-1:
    const r0x = (d2y * d3z - d2z * d3y) * invDet, r0y = (d3x * d2z - d2x * d3z) * invDet, r0z = (d2x * d3y - d3x * d2y) * invDet;
    const r1x = (d3y * d1z - d1y * d3z) * invDet, r1y = (d1x * d3z - d3x * d1z) * invDet, r1z = (d3x * d1y - d1x * d3y) * invDet;
    const r2x = (d1y * d2z - d2y * d1z) * invDet, r2y = (d2x * d1z - d1x * d2z) * invDet, r2z = (d1x * d2y - d2x * d1y) * invDet;
    const b = ti * 12;
    tetDmInv[b + 0] = r0x; tetDmInv[b + 1] = r0y; tetDmInv[b + 2] = r0z;
    tetDmInv[b + 4] = r1x; tetDmInv[b + 5] = r1y; tetDmInv[b + 6] = r1z;
    tetDmInv[b + 8] = r2x; tetDmInv[b + 9] = r2y; tetDmInv[b + 10] = r2z;

    const cx = p0x + 0.25 * (d1x + d2x + d3x);
    const cy = p0y + 0.25 * (d1y + d2y + d3y);
    const cz = p0z + 0.25 * (d1z + d2z + d3z);
    const E = youngFn(cx, cy, cz, ti);
    const mu = E / (2.0 * (1.0 + nu));
    const lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    tetMat[ti * 4 + 0] = vol; tetMat[ti * 4 + 1] = mu; tetMat[ti * 4 + 2] = lam;

    const m4 = (density * vol) * 0.25;
    massAcc[i0] += m4; massAcc[i1] += m4; massAcc[i2] += m4; massAcc[i3] += m4;

    const verts = [i0, i1, i2, i3];
    for (let a = 0; a < 4; a++) for (let bb = a + 1; bb < 4; bb++) {
      adjSets[verts[a]].add(verts[bb]);
      adjSets[verts[bb]].add(verts[a]);
    }
    const bFaces = [
      [i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i0, i3, i2],
    ];
    for (const bf of bFaces) {
      const s = [...bf].sort((a, b) => a - b);
      const key = `${s[0]}_${s[1]}_${s[2]}`;
      const cur = faceCounts.get(key);
      if (cur) cur.count++;
      else faceCounts.set(key, { count: 1, tri: bf });
    }
  }

  for (let i = 0; i < N; i++) positions[i * 4 + 3] = Math.max(massAcc[i], 1e-4);

  const bTris = [];
  const edgeSet = new Set();
  const edgesArr = [];
  for (const entry of faceCounts.values()) {
    if (entry.count === 1) {
      const [a, b, c] = entry.tri;
      bTris.push(a, b, c, 0);
      for (const [u, v] of [[a, b], [b, c], [c, a]]) {
        const lo = u < v ? u : v, hi = u < v ? v : u;
        const ek = lo * N + hi;
        if (!edgeSet.has(ek)) { edgeSet.add(ek); edgesArr.push(lo, hi); }
      }
    }
  }

  const F = bTris.length / 4;
  const { csrRowPtr, csrNeighbors } = buildCsrFromEdges(N, adjSets);
  const coarse = buildCoarseGraph(N, csrRowPtr, csrNeighbors, opts.clusterSize ?? 16);

  return {
    positions,
    restPos,
    restExclR2: 0.01,
    pinned,
    faces: new Uint32Array(bTris),
    faceDmInv: new Float32Array(F * 4),
    faceArea: new Float32Array(F), // 0 => tet visual/contact boundary, no membrane energy
    hinges: new Uint32Array(0),
    hingeWeight: new Float32Array(0),
    edges: new Uint32Array(edgesArr),
    tets,
    tetDmInv,
    tetMat,
    csrRowPtr,
    csrNeighbors,
    clusterId: coarse.clusterId,
    clusterInvSize: coarse.clusterInvSize,
    coarseRowPtr: coarse.coarseRowPtr,
    coarseNeighbors: coarse.coarseNeighbors,
  };
}
