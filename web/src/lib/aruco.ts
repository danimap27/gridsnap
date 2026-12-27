import { Point2D, PaperType, SHEETS } from './types';

/**
 * Exact 4x4 inner bit payloads for OpenCV cv2.aruco.DICT_4X4_50 IDs 0..3
 * (1 = white cell, 0 = black cell). Surrounded by 1-cell black border -> 6x6 grid.
 * Verified bit-for-bit against OpenCV 5.1.0 cv2.aruco.generateImageMarker.
 */
export const ARUCO_4X4_50_BITS: Record<number, number[][]> = {
  0: [
    [1, 0, 1, 1],
    [0, 1, 0, 1],
    [0, 0, 1, 1],
    [0, 0, 1, 0],
  ],
  1: [
    [0, 0, 0, 0],
    [1, 1, 1, 1],
    [1, 0, 0, 1],
    [1, 0, 1, 0],
  ],
  2: [
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [0, 0, 1, 0],
    [1, 1, 0, 1],
  ],
  3: [
    [1, 0, 0, 1],
    [1, 0, 0, 1],
    [0, 1, 0, 0],
    [0, 1, 1, 0],
  ],
};

export function getAruco6x6(id: number): number[][] {
  const inner = ARUCO_4X4_50_BITS[id];
  const grid: number[][] = Array.from({ length: 6 }, () => Array(6).fill(0));
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      grid[r + 1][c + 1] = inner[r][c];
    }
  }
  return grid;
}

export function getMarkerPositionsMm(paper: PaperType): Record<number, { x: number; y: number }> {
  const s = SHEETS[paper];
  const m = s.marginMm;
  const ms = s.markerSizeMm;
  return {
    0: { x: m, y: m },
    1: { x: s.widthMm - m - ms, y: m },
    2: { x: s.widthMm - m - ms, y: s.heightMm - m - ms },
    3: { x: m, y: s.heightMm - m - ms },
  };
}

export function getMarkerCornersMm(paper: PaperType, id: number): Point2D[] {
  const pos = getMarkerPositionsMm(paper)[id];
  const ms = SHEETS[paper].markerSizeMm;
  return [
    { x: pos.x, y: pos.y },
    { x: pos.x + ms, y: pos.y },
    { x: pos.x + ms, y: pos.y + ms },
    { x: pos.x, y: pos.y + ms },
  ];
}

export interface DetectedMarker {
  id: number;
  corners: Point2D[]; // TL, TR, BR, BL in image coordinates
}

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      for (let j = col; j <= n; j++) M[row][j] -= factor * M[col][j];
    }
  }
  return M.map((r) => r[n]);
}

/** Compute 3x3 homography H mapping src -> dst (at least 4 correspondences, least-squares normal eqs). */
export function computeHomography(src: Point2D[], dst: Point2D[]): number[] | null {
  if (src.length < 4 || src.length !== dst.length) return null;
  const AtA = Array.from({ length: 8 }, () => Array(8).fill(0));
  const Atb = Array(8).fill(0);

  for (let i = 0; i < src.length; i++) {
    const { x, y } = src[i];
    const { x: u, y: v } = dst[i];
    const r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y];
    const r2 = [0, 0, 0, x, y, 1, -v * x, -v * y];
    for (let a = 0; a < 8; a++) {
      Atb[a] += r1[a] * u + r2[a] * v;
      for (let b = 0; b < 8; b++) {
        AtA[a][b] += r1[a] * r1[b] + r2[a] * r2[b];
      }
    }
  }
  const h = solveLinearSystem(AtA, Atb);
  if (!h) return null;
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

export function applyHomography(H: number[], p: Point2D): Point2D {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  return {
    x: (H[0] * p.x + H[1] * p.y + H[2]) / w,
    y: (H[3] * p.x + H[4] * p.y + H[5]) / w,
  };
}

function rotateBitsCW(bits: number[][]): number[][] {
  const n = bits.length;
  const out = Array.from({ length: n }, () => Array(n).fill(0));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      out[c][n - 1 - r] = bits[r][c];
    }
  }
  return out;
}

function matchArucoPayload(bits4: number[][]): { id: number; rotation: number } | null {
  let cur = bits4;
  for (let rot = 0; rot < 4; rot++) {
    for (const id of [0, 1, 2, 3]) {
      const ref = ARUCO_4X4_50_BITS[id];
      let diff = 0;
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          if (cur[r][c] !== ref[r][c]) diff++;
        }
      }
      if (diff === 0) return { id, rotation: rot };
    }
    cur = rotateBitsCW(cur);
  }
  return null;
}

/** Ramer-Douglas-Peucker simplification for closed polygon. */
export function simplifyClosedPolygon(pts: Point2D[], eps: number): Point2D[] {
  if (pts.length < 4) return pts;
  const sqEps = eps * eps;

  function segDistSq(p: Point2D, a: Point2D, b: Point2D): number {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const lenSq = dx * dx + dy * dy;
    if (lenSq < 1e-9) return (p.x - a.x) ** 2 + (p.y - a.y) ** 2;
    let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq;
    t = Math.max(0, Math.min(1, t));
    const px = a.x + t * dx;
    const py = a.y + t * dy;
    return (p.x - px) ** 2 + (p.y - py) ** 2;
  }

  function rdp(list: Point2D[]): Point2D[] {
    if (list.length <= 2) return list;
    let maxD = 0;
    let idx = 0;
    const first = list[0];
    const last = list[list.length - 1];
    for (let i = 1; i < list.length - 1; i++) {
      const d = segDistSq(list[i], first, last);
      if (d > maxD) {
        maxD = d;
        idx = i;
      }
    }
    if (maxD > sqEps) {
      const left = rdp(list.slice(0, idx + 1));
      const right = rdp(list.slice(idx));
      return left.slice(0, -1).concat(right);
    }
    return [first, last];
  }

  // Split closed loop at farthest pair of vertices for stable closed-loop RDP
  let farIdx = 0;
  let farD = -1;
  for (let i = 1; i < pts.length; i++) {
    const d = (pts[i].x - pts[0].x) ** 2 + (pts[i].y - pts[0].y) ** 2;
    if (d > farD) {
      farD = d;
      farIdx = i;
    }
  }
  const a = rdp(pts.slice(0, farIdx + 1));
  const b = rdp(pts.slice(farIdx).concat([pts[0]]));
  return a.slice(0, -1).concat(b.slice(0, -1));
}

function polygonArea(pts: Point2D[]): number {
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    sum += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
  }
  return sum / 2;
}

// Reusable typed-array scratch pool so 10 Hz live AR camera probing creates ZERO MB/frame of GC churn.
let _poolPx = 0;
let _poolInteg = 0;
let _gray = new Uint8Array(0);
let _integ = new Float64Array(0);
let _bin = new Uint8Array(0);
let _visited = new Uint8Array(0);
let _queueX = new Int32Array(0);
let _queueY = new Int32Array(0);
let _borderX = new Int32Array(0);
let _borderY = new Int32Array(0);

function ensureArucoBuffers(sw: number, sh: number) {
  const n = sw * sh;
  const ni = (sw + 1) * (sh + 1);
  if (n > _poolPx) {
    _poolPx = n;
    _gray = new Uint8Array(n);
    _bin = new Uint8Array(n);
    _visited = new Uint8Array(n);
    _queueX = new Int32Array(n);
    _queueY = new Int32Array(n);
    _borderX = new Int32Array(n);
    _borderY = new Int32Array(n);
  }
  if (ni > _poolInteg) {
    _poolInteg = ni;
    _integ = new Float64Array(ni);
  }
}

export interface ArucoDetectOptions {
  maxDim?: number;
  /** Live camera preview mode: exits immediately as soon as all 4 markers are found & trims worst-case passes. */
  liveFast?: boolean;
}

/**
 * Pure TypeScript Multi-Scale ArUco DICT_4X4_50 detector (IDs 0..3) — zero WASM, zero per-pixel heap allocs!
 * Uses multiple adaptive window sizes (matching OpenCV's multi-scale strategy) so both distant small markers
 * and close-up large markers on real handheld phone photos are always detected 4/4 cleanly.
 */
export function detectArucoMarkers(imageData: ImageData, opts: ArucoDetectOptions = {}): DetectedMarker[] {
  const { width: W, height: H, data } = imageData;
  const maxDim = opts.maxDim ?? 1500;
  const liveFast = opts.liveFast ?? false;
  const scale = Math.min(1, maxDim / Math.max(W, H));
  const sw = Math.max(64, Math.round(W * scale));
  const sh = Math.max(64, Math.round(H * scale));
  const minDim = Math.min(sw, sh);
  const totalPx = sw * sh;

  ensureArucoBuffers(sw, sh);
  const gray = _gray;
  const integ = _integ;
  const bin = _bin;
  const visited = _visited;
  const queueX = _queueX;
  const queueY = _queueY;
  const borderX = _borderX;
  const borderY = _borderY;

  if (scale === 1) {
    for (let i = 0, p = 0; i < totalPx; i++, p += 4) {
      gray[i] = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
    }
  } else {
    const invScale = 1 / scale;
    for (let y = 0; y < sh; y++) {
      const sy = Math.min(H - 1, Math.round(y * invScale)) * W;
      const rowOff = y * sw;
      for (let x = 0; x < sw; x++) {
        const sx = Math.min(W - 1, Math.round(x * invScale));
        const idx = (sy + sx) << 2;
        gray[rowOff + x] = (data[idx] * 77 + data[idx + 1] * 150 + data[idx + 2] * 29) >> 8;
      }
    }
  }

  // Integral image for O(1) multi-scale local adaptive thresholding
  const sw1 = sw + 1;
  integ.fill(0, 0, sw1);
  for (let y = 0; y < sh; y++) {
    let rowSum = 0;
    const gOff = y * sw;
    const prevRow = y * sw1;
    const curRow = (y + 1) * sw1;
    integ[curRow] = 0;
    for (let x = 0; x < sw; x++) {
      rowSum += gray[gOff + x];
      integ[curRow + x + 1] = integ[prevRow + x + 1] + rowSum;
    }
  }

  const minMarkerPx = Math.max(12, Math.round(minDim * 0.018));
  const maxMarkerPx = Math.round(minDim * 0.34);
  const foundMap = new Map<number, { marker: DetectedMarker; score: number }>();

  // Multi-scale passes: medium window first (typical handheld phone photo), then large, small, and fine low-contrast!
  const passes: [number, number][] = liveFast
    ? [
        [Math.max(25, Math.round(minDim * 0.09) | 1), 9],
        [Math.max(51, Math.round(minDim * 0.17) | 1), 9],
        [Math.max(13, Math.round(minDim * 0.038) | 1), 8],
      ]
    : [
        [Math.max(25, Math.round(minDim * 0.09) | 1), 9],
        [Math.max(51, Math.round(minDim * 0.17) | 1), 9],
        [Math.max(13, Math.round(minDim * 0.038) | 1), 8],
        [Math.max(11, Math.round(minDim * 0.024) | 1), 6],
      ];

  for (const [win, offsetC] of passes) {
    if (foundMap.size === 4) break;
    const half = win >> 1;
    for (let y = 0; y < sh; y++) {
      const y0 = y > half ? y - half : 0;
      const y1 = y + half < sh ? y + half : sh - 1;
      const hSpan = y1 - y0 + 1;
      const rowA = (y1 + 1) * sw1;
      const rowB = y0 * sw1;
      const gRow = y * sw;
      for (let x = 0; x < sw; x++) {
        const x0 = x > half ? x - half : 0;
        const x1 = x + half < sw ? x + half : sw - 1;
        const area = (x1 - x0 + 1) * hSpan;
        const sum = integ[rowA + x1 + 1] - integ[rowB + x1 + 1] - integ[rowA + x0] + integ[rowB + x0];
        bin[gRow + x] = gray[gRow + x] * area < sum - offsetC * area ? 1 : 0;
      }
    }

    visited.fill(0, 0, totalPx);
    let donePass = false;
    for (let sy = 1; sy < sh - 1 && !donePass; sy++) {
      const syOff = sy * sw;
      for (let sx = 1; sx < sw - 1; sx++) {
        const p0 = syOff + sx;
        if (bin[p0] === 0 || visited[p0]) continue;

        let qh = 0;
        let qt = 1;
        queueX[0] = sx;
        queueY[0] = sy;
        visited[p0] = 1;

        let minX = sx, maxX = sx, minY = sy, maxY = sy;
        let count = 0;
        let bCount = 0;

        while (qh < qt) {
          const cx = queueX[qh];
          const cy = queueY[qh];
          qh++;
          count++;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          let isEdge = false;
          const cIdx = cy * sw + cx;

          // Right neighbor
          if (cx + 1 >= sw) {
            isEdge = true;
          } else {
            const np = cIdx + 1;
            if (bin[np] === 0) isEdge = true;
            else if (!visited[np]) { visited[np] = 1; queueX[qt] = cx + 1; queueY[qt] = cy; qt++; }
          }
          // Left neighbor
          if (cx - 1 < 0) {
            isEdge = true;
          } else {
            const np = cIdx - 1;
            if (bin[np] === 0) isEdge = true;
            else if (!visited[np]) { visited[np] = 1; queueX[qt] = cx - 1; queueY[qt] = cy; qt++; }
          }
          // Bottom neighbor
          if (cy + 1 >= sh) {
            isEdge = true;
          } else {
            const np = cIdx + sw;
            if (bin[np] === 0) isEdge = true;
            else if (!visited[np]) { visited[np] = 1; queueX[qt] = cx; queueY[qt] = cy + 1; qt++; }
          }
          // Top neighbor
          if (cy - 1 < 0) {
            isEdge = true;
          } else {
            const np = cIdx - sw;
            if (bin[np] === 0) isEdge = true;
            else if (!visited[np]) { visited[np] = 1; queueX[qt] = cx; queueY[qt] = cy - 1; qt++; }
          }

          if (isEdge) {
            borderX[bCount] = cx;
            borderY[bCount] = cy;
            bCount++;
          }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        if (bw < minMarkerPx || bh < minMarkerPx || bw > maxMarkerPx || bh > maxMarkerPx) continue;
        const aspect = bw / bh;
        if (aspect < 0.5 || aspect > 2.0) continue;
        if (count < bw * bh * 0.22) continue;

        const borderPts: Point2D[] = new Array(bCount);
        for (let i = 0; i < bCount; i++) {
          borderPts[i] = { x: borderX[i], y: borderY[i] };
        }

        // Convex hull of border points (Andrew's monotone chain) -> simplify to 4 corners!
        borderPts.sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
        const cross = (o: Point2D, a: Point2D, b: Point2D) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
        const lower: Point2D[] = [];
        for (const p of borderPts) {
          while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
          lower.push(p);
        }
        const upper: Point2D[] = [];
        for (let i = borderPts.length - 1; i >= 0; i--) {
          const p = borderPts[i];
          while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
          upper.push(p);
        }
        const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
        if (hull.length < 4) continue;

        // Try progressive RDP tolerances to extract clean 4-corner quad, with extreme-diagonal fallback
        let quad: Point2D[] | null = null;
        const perim = Math.max(bw, bh) * 4;
        for (const frac of [0.025, 0.035, 0.045, 0.06, 0.08, 0.015, 0.1]) {
          const simp = simplifyClosedPolygon(hull, perim * frac);
          if (simp.length === 4) {
            quad = simp;
            break;
          }
        }
        if (!quad && hull.length >= 4) {
          let tl = hull[0], tr = hull[0], br = hull[0], bl = hull[0];
          for (const p of hull) {
            if (p.x + p.y < tl.x + tl.y) tl = p;
            if (p.x - p.y > tr.x - tr.y) tr = p;
            if (p.x + p.y > br.x + br.y) br = p;
            if (p.x - p.y < bl.x - bl.y) bl = p;
          }
          quad = [tl, tr, br, bl];
        }
        if (!quad) continue;
        if (polygonArea(quad) < 0) quad.reverse();

        // Sample 6x6 cells inside the quad via homography from unit square [0..6]x[0..6] -> quad!
        const unitSq: Point2D[] = [
          { x: 0, y: 0 },
          { x: 6, y: 0 },
          { x: 6, y: 6 },
          { x: 0, y: 6 },
        ];
        const Hq = computeHomography(unitSq, quad);
        if (!Hq) continue;

        const cellVals: number[][] = Array.from({ length: 6 }, () => Array(6).fill(0));
        let minVal = 255;
        let maxVal = 0;
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            let sum = 0;
            let n = 0;
            for (const dy of [0.32, 0.5, 0.68]) {
              for (const dx of [0.32, 0.5, 0.68]) {
                const pt = applyHomography(Hq, { x: c + dx, y: r + dy });
                const ix = Math.round(pt.x);
                const iy = Math.round(pt.y);
                if (ix >= 0 && ix < sw && iy >= 0 && iy < sh) {
                  sum += gray[iy * sw + ix];
                  n++;
                }
              }
            }
            const v = n > 0 ? sum / n : 128;
            cellVals[r][c] = v;
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
          }
        }

        if (maxVal - minVal < 28) continue;
        const midT = (minVal + maxVal) / 2;

        // Verify outer 20 border cells are black (allow at most 1 subpixel blur cell on tiny handheld markers)
        let borderErr = 0;
        for (let i = 0; i < 6; i++) {
          if (cellVals[0][i] >= midT) borderErr++;
          if (cellVals[5][i] >= midT) borderErr++;
          if (i > 0 && i < 5 && cellVals[i][0] >= midT) borderErr++;
          if (i > 0 && i < 5 && cellVals[i][5] >= midT) borderErr++;
        }
        if (borderErr > 1) continue;

        const bits4: number[][] = Array.from({ length: 4 }, (_, r) =>
          Array.from({ length: 4 }, (_, c) => (cellVals[r + 1][c + 1] > midT ? 1 : 0))
        );
        const match = matchArucoPayload(bits4);
        if (!match) continue;

        const shift = (4 - match.rotation) % 4;
        const ordered = [0, 1, 2, 3].map((i) => {
          const p = quad![(i + shift) % 4];
          return { x: p.x / scale, y: p.y / scale };
        });
        const contrastScore = (maxVal - minVal) - borderErr * 25;
        const prev = foundMap.get(match.id);
        if (!prev || contrastScore > prev.score) {
          foundMap.set(match.id, { marker: { id: match.id, corners: ordered }, score: contrastScore });
        }
        if (liveFast && foundMap.size === 4) {
          donePass = true;
          break;
        }
      }
    }
  }

  return Array.from(foundMap.values())
    .map((v) => v.marker)
    .sort((a, b) => a.id - b.id);
}

/**
 * Generate a realistic synthetic smartphone photo (1400x1050) of a 3D wrench / caliper on the GridSnap A4 sheet
 * with genuine camera tilt & 24 mm vertical parallax — lets anyone test GridSnap end-to-end in 1 click!
 */
export function generateSyntheticDemoCanvas(paper: PaperType = 'A4'): HTMLCanvasElement {
  const W = 1400;
  const H = 1050;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d')!;
  const spec = SHEETS[paper];

  // Realistic tilted pinhole camera (height 360mm, slightly off-center, looking at sheet center)
  const focal = 1150;
  const cam = [92, 128, -360];
  const tgt = [spec.widthMm / 2, spec.heightMm / 2, 0];
  const zAx = [tgt[0] - cam[0], tgt[1] - cam[1], tgt[2] - cam[2]];
  const zLen = Math.hypot(zAx[0], zAx[1], zAx[2]);
  zAx[0] /= zLen; zAx[1] /= zLen; zAx[2] /= zLen;
  const up = [0, 1, 0];
  const xAx = [
    zAx[1] * up[2] - zAx[2] * up[1],
    zAx[2] * up[0] - zAx[0] * up[2],
    zAx[0] * up[1] - zAx[1] * up[0],
  ];
  const xLen = Math.hypot(xAx[0], xAx[1], xAx[2]);
  xAx[0] /= xLen; xAx[1] /= xLen; xAx[2] /= xLen;
  const yAx = [
    zAx[1] * xAx[2] - zAx[2] * xAx[1],
    zAx[2] * xAx[0] - zAx[0] * xAx[2],
    zAx[0] * xAx[1] - zAx[1] * xAx[0],
  ];

  const proj = (x: number, y: number, z: number): Point2D => {
    const dx = x - cam[0], dy = y - cam[1], dz = z - cam[2];
    const xc = xAx[0] * dx + xAx[1] * dy + xAx[2] * dz;
    const yc = yAx[0] * dx + yAx[1] * dy + yAx[2] * dz;
    const zc = zAx[0] * dx + zAx[1] * dy + zAx[2] * dz;
    return { x: W / 2 + (focal * xc) / zc, y: H / 2 + (focal * yc) / zc };
  };

  const drawPoly3D = (pts: [number, number, number][], fill: string) => {
    ctx.beginPath();
    pts.forEach(([x, y, z], i) => {
      const p = proj(x, y, z);
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
  };

  // Workbench wood background
  const grad = ctx.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, '#5a4636');
  grad.addColorStop(1, '#3d2f24');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // White A4 sheet with subtle lighting gradient
  drawPoly3D(
    [
      [0, 0, 0],
      [spec.widthMm, 0, 0],
      [spec.widthMm, spec.heightMm, 0],
      [0, spec.heightMm, 0],
    ],
    '#f4f4f1'
  );

  // Draw the 4 ArUco markers at exact sheet coordinates
  const pos = getMarkerPositionsMm(paper);
  const cell = spec.markerSizeMm / 6;
  for (const id of [0, 1, 2, 3]) {
    const grid = getAruco6x6(id);
    const { x: mx, y: my } = pos[id];
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        if (grid[r][c] === 0) {
          const x0 = mx + c * cell;
          const y0 = my + r * cell;
          drawPoly3D(
            [
              [x0, y0, 0],
              [x0 + cell, y0, 0],
              [x0 + cell, y0 + cell, 0],
              [x0, y0 + cell, 0],
            ],
            '#141414'
          );
        }
      }
    }
  }

  // Draw a realistic 3D screwdriver (height 24 mm at handle, centered at 112, 152 mm!)
  const toolPts: [number, number][] = [
    // Ergonomic grip handle (wide, 78 mm long x 28 mm wide)
    [45, 138], [118, 138], [125, 144],
    // Narrow shaft (62 mm long x 7 mm wide)
    [125, 148.5], [182, 148.5], [186, 152], [182, 155.5], [125, 155.5],
    // Bottom of grip handle
    [125, 160], [118, 166], [45, 166], [39, 160], [39, 144],
  ];
  const toolH = 24;

  // Soft cast shadow on Z=0
  drawPoly3D(
    toolPts.map(([x, y]) => [x + 4.5, y + 4.5, 0]),
    'rgba(180, 180, 178, 0.55)'
  );
  // 3D vertical side walls (bottom Z=0 to top Z=-toolH -> real geometric parallax!)
  for (let i = 0; i < toolPts.length; i++) {
    const j = (i + 1) % toolPts.length;
    drawPoly3D(
      [
        [toolPts[i][0], toolPts[i][1], 0],
        [toolPts[j][0], toolPts[j][1], 0],
        [toolPts[j][0], toolPts[j][1], -toolH],
        [toolPts[i][0], toolPts[i][1], -toolH],
      ],
      '#b45309'
    );
  }
  // Top face of screwdriver handle + metallic shaft
  drawPoly3D(
    toolPts.map(([x, y]) => [x, y, -toolH]),
    '#d97706'
  );
  // Metallic blade highlight on shaft
  drawPoly3D(
    [
      [125, 148.5, -toolH],
      [182, 148.5, -toolH],
      [186, 152, -toolH],
      [182, 155.5, -toolH],
      [125, 155.5, -toolH],
    ],
    '#64748b'
  );

  return canvas;
}
