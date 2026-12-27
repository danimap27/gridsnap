import {
  BgMode,
  CameraPose,
  ContourSnapMode,
  DetectedPaperScale,
  FingerNotch,
  PaperType,
  Point2D,
  ShadowSample,
  SHEETS,
  ToolTrace,
} from './types';
import {
  applyHomography,
  computeHomography,
  detectArucoMarkers,
  getMarkerCornersMm,
  simplifyClosedPolygon,
} from './aruco';

/**
 * Closed-form Zhang (2000) planar homography decomposition to recover 3D camera height Z_cam & tilt
 * without needing OpenCV WASM! Refines focal length f by minimizing ||r1||-||r2|| & |r1·r2|.
 */
export function estimateCameraPoseFromHomography(
  H_sheetToImg: number[],
  imgW: number,
  imgH: number,
  mode: 'aruco' | 'manual_corners',
  markersFound: number
): CameraPose {
  const cx = imgW / 2;
  const cy = imgH / 2;
  const maxDim = Math.max(imgW, imgH);

  let bestScore = Infinity;
  let bestPose: CameraPose = {
    camX: 105,
    camY: 148.5,
    camZ: 380,
    tiltDeg: 0,
    focalPx: 0.85 * maxDim,
    mode,
    markersFound,
    printerScalePct: 100,
  };

  for (let k = 0; k <= 30; k++) {
    const f = maxDim * (0.68 + (0.65 * k) / 30);
    // M = K^{-1} * H where K^{-1} = [[1/f, 0, -cx/f], [0, 1/f, -cy/f], [0, 0, 1]]
    const h = H_sheetToImg;
    const m1 = [(h[0] - cx * h[6]) / f, (h[3] - cy * h[6]) / f, h[6]];
    const m2 = [(h[1] - cx * h[7]) / f, (h[4] - cy * h[7]) / f, h[7]];
    const m3 = [(h[2] - cx * h[8]) / f, (h[5] - cy * h[8]) / f, h[8]];

    const n1 = Math.hypot(m1[0], m1[1], m1[2]);
    const n2 = Math.hypot(m2[0], m2[1], m2[2]);
    if (n1 < 1e-9 || n2 < 1e-9) continue;

    const dot = (m1[0] * m2[0] + m1[1] * m2[1] + m1[2] * m2[2]) / (n1 * n2);
    const normDiff = Math.abs(n1 - n2) / ((n1 + n2) / 2);
    const prior = 0.015 * Math.abs(f / maxDim - 0.84);
    const score = Math.abs(dot) + normDiff + prior;

    const lambda = 2 / (n1 + n2);
    const r1 = [m1[0] * lambda, m1[1] * lambda, m1[2] * lambda];
    const r2 = [m2[0] * lambda, m2[1] * lambda, m2[2] * lambda];
    const r3 = [
      r1[1] * r2[2] - r1[2] * r2[1],
      r1[2] * r2[0] - r1[0] * r2[2],
      r1[0] * r2[1] - r1[1] * r2[0],
    ];
    const r3n = Math.hypot(r3[0], r3[1], r3[2]) || 1;
    r3[0] /= r3n; r3[1] /= r3n; r3[2] /= r3n;

    const t = [m3[0] * lambda, m3[1] * lambda, m3[2] * lambda];
    // Camera center in board coords: C = -R^T * t
    const camX = -(r1[0] * t[0] + r1[1] * t[1] + r1[2] * t[2]);
    const camY = -(r2[0] * t[0] + r2[1] * t[1] + r2[2] * t[2]);
    const camZ = Math.abs(-(r3[0] * t[0] + r3[1] * t[1] + r3[2] * t[2]));
    if (camZ < 90 || camZ > 2500) continue;

    const tiltDeg = (Math.acos(Math.min(1, Math.abs(r3[2]))) * 180) / Math.PI;
    if (score < bestScore) {
      bestScore = score;
      bestPose = {
        camX,
        camY,
        camZ,
        tiltDeg,
        focalPx: f,
        mode,
        markersFound,
        printerScalePct: 100,
      };
    }
  }
  return bestPose;
}

/** Exact 3D ray-plane parallax correction for silhouette of height `hEff` mm above the sheet. */
export function applyParallaxToPolygon(
  polySheetMm: Point2D[],
  pose: CameraPose,
  hEffMm: number,
  paperScale = 1.0
): { corrected: Point2D[]; maxShiftMm: number } {
  const s = Math.max(0.5, Math.min(1.5, paperScale));
  const camZReal = pose.camZ * s;
  if (hEffMm <= 0 || camZReal <= hEffMm + 15) {
    return { corrected: polySheetMm.map((p) => ({ ...p })), maxShiftMm: 0 };
  }
  const factor = 1 - hEffMm / camZReal;
  let maxShift = 0;
  const corrected = polySheetMm.map((p) => {
    const nx = pose.camX + (p.x - pose.camX) * factor;
    const ny = pose.camY + (p.y - pose.camY) * factor;
    const shift = Math.hypot(nx - p.x, ny - p.y) * s;
    if (shift > maxShift) maxShift = shift;
    return { x: nx, y: ny };
  });
  return { corrected, maxShiftMm: maxShift };
}

/**
 * Compute automatic PCA opposing finger scoops using TRUE area-weighted centroid (Green's theorem)
 * + uniformly resampled boundary (so dense vertices on one edge NEVER skew the center!)
 * + guaranteed overlap into the cavity wall (so scoops NEVER float detached on asymmetric tools like scissors!).
 */
export function computeAutoFingerNotches(polyCenteredMm: Point2D[], radiusMm = 10.5): FingerNotch[] {
  const n = polyCenteredMm.length;
  if (n < 3) return [];

  // 1. Area-weighted shoelace centroid (immune to uneven vertex density on straight vs curved walls!)
  let area2 = 0, cxSum = 0, cySum = 0;
  for (let i = 0; i < n; i++) {
    const a = polyCenteredMm[i];
    const b = polyCenteredMm[(i + 1) % n];
    const cr = a.x * b.y - b.x * a.y;
    area2 += cr;
    cxSum += (a.x + b.x) * cr;
    cySum += (a.y + b.y) * cr;
  }
  let cx = 0, cy = 0;
  if (Math.abs(area2) > 1e-4) {
    cx = cxSum / (3 * area2);
    cy = cySum / (3 * area2);
  } else {
    for (const p of polyCenteredMm) { cx += p.x; cy += p.y; }
    cx /= n; cy /= n;
  }

  // 2. Resample perimeter uniformly (~2 mm spacing) for unbiased PCA axes & exact cross-section measurements
  const resampled: Point2D[] = [];
  for (let i = 0; i < n; i++) {
    const a = polyCenteredMm[i];
    const b = polyCenteredMm[(i + 1) % n];
    const segLen = Math.hypot(b.x - a.x, b.y - a.y);
    const steps = Math.max(1, Math.round(segLen / 2.0));
    for (let k = 0; k < steps; k++) {
      const u = k / steps;
      resampled.push({ x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u });
    }
  }

  let cxx = 0, cxy = 0, cyy = 0;
  for (const p of resampled) {
    const dx = p.x - cx, dy = p.y - cy;
    cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
  }
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const majX = Math.cos(theta), majY = Math.sin(theta);
  const minX = -majY, minY = majX;

  // 3. Exact ray-segment intersection right through the area centroid (pm = 0) along the minor axis!
  // This guarantees BOTH anchor points lie strictly ON the actual polygon wall (even on sharply tapered
  // or asymmetric tools like scissors!), so finger scoops NEVER float detached in 3D!
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const a = polyCenteredMm[i];
    const b = polyCenteredMm[(i + 1) % n];
    const pma = (a.x - cx) * majX + (a.y - cy) * majY;
    const pmb = (b.x - cx) * majX + (b.y - cy) * majY;
    if ((pma <= 0 && pmb >= 0) || (pma >= 0 && pmb <= 0)) {
      const denom = pmb - pma;
      const t = Math.abs(denom) > 1e-6 ? -pma / denom : 0.5;
      const ix = a.x + (b.x - a.x) * t;
      const iy = a.y + (b.y - a.y) * t;
      const pn = (ix - cx) * minX + (iy - cy) * minY;
      if (pn < lo) lo = pn;
      if (pn > hi) hi = pn;
    }
  }
  // Fallback if degenerate polygon had no clean crossing
  if (!isFinite(lo) || !isFinite(hi) || hi - lo < 1.5) {
    lo = Infinity; hi = -Infinity;
    for (const p of resampled) {
      const pn = (p.x - cx) * minX + (p.y - cy) * minY;
      if (pn < lo) lo = pn;
      if (pn > hi) hi = pn;
    }
  }
  if (!isFinite(lo) || !isFinite(hi)) { lo = -10; hi = 10; }

  // 25% outward offset embeds 75% of the scoop radius right through the polygon wall -> always merged!
  const out = radiusMm * 0.25;
  return [
    { x: cx + minX * (hi + out), y: cy + minY * (hi + out), radius: radiusMm },
    { x: cx + minX * (lo - out), y: cy + minY * (lo - out), radius: radiusMm },
  ];
}

/** Chaikin corner-cutting curve smoothing or PCA primitive fitting (rounded rect, circle, capsule). */
export function refineContourPolygon(basePoly: Point2D[], mode: ContourSnapMode = 'free'): Point2D[] {
  if (basePoly.length < 3 || mode === 'free') return basePoly.map((p) => ({ ...p }));

  if (mode === 'smooth') {
    let pts = basePoly.map((p) => ({ ...p }));
    for (let iter = 0; iter < 2; iter++) {
      const next: Point2D[] = [];
      const n = pts.length;
      for (let i = 0; i < n; i++) {
        const a = pts[i];
        const b = pts[(i + 1) % n];
        next.push({ x: 0.75 * a.x + 0.25 * b.x, y: 0.75 * a.y + 0.25 * b.y });
        next.push({ x: 0.25 * a.x + 0.75 * b.x, y: 0.25 * a.y + 0.75 * b.y });
      }
      pts = next;
    }
    return pts;
  }

  // Compute PCA principal axes & oriented bounding box around centroid
  let cx = 0, cy = 0;
  for (const p of basePoly) { cx += p.x; cy += p.y; }
  cx /= basePoly.length;
  cy /= basePoly.length;

  let cxx = 0, cxy = 0, cyy = 0;
  for (const p of basePoly) {
    const dx = p.x - cx, dy = p.y - cy;
    cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
  }
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const ux = Math.cos(theta), uy = Math.sin(theta);
  const vx = -uy, vy = ux;

  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (const p of basePoly) {
    const dx = p.x - cx, dy = p.y - cy;
    const pu = dx * ux + dy * uy;
    const pv = dx * vx + dy * vy;
    if (pu < minU) minU = pu;
    if (pu > maxU) maxU = pu;
    if (pv < minV) minV = pv;
    if (pv > maxV) maxV = pv;
  }
  const w = Math.max(2, maxU - minU);
  const h = Math.max(2, maxV - minV);
  const midU = (minU + maxU) / 2;
  const midV = (minV + maxV) / 2;
  const ocx = cx + midU * ux + midV * vx;
  const ocy = cy + midU * uy + midV * vy;

  if (mode === 'circle') {
    const r = Math.max(w, h) / 2;
    const out: Point2D[] = [];
    const segs = 32;
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      out.push({ x: ocx + Math.cos(a) * r, y: ocy + Math.sin(a) * r });
    }
    return out;
  }

  // Rounded rectangle or capsule in oriented frame
  const r = mode === 'capsule' ? Math.min(w, h) / 2 - 0.05 : Math.min(3.0, Math.min(w, h) * 0.16);
  const hw = w / 2 - r;
  const hh = h / 2 - r;
  const local: Point2D[] = [];
  const corners = [
    [hw, hh, 0],
    [-hw, hh, Math.PI / 2],
    [-hw, -hh, Math.PI],
    [hw, -hh, (3 * Math.PI) / 2],
  ];
  const segs = mode === 'capsule' ? 10 : 6;
  for (const [lx, ly, a0] of corners) {
    for (let i = 0; i <= segs; i++) {
      const a = a0 + (i / segs) * (Math.PI / 2);
      local.push({ x: lx + Math.cos(a) * r, y: ly + Math.sin(a) * r });
    }
  }
  return local.map((lp) => ({
    x: ocx + lp.x * ux + lp.y * vx,
    y: ocy + lp.x * uy + lp.y * vy,
  }));
}

/** Auto-pack multiple tools (or test 0°/45°/90° for a single tool) to minimize Gridfinity 42 mm cells. */
export function autoPackTools(tools: ToolTrace[], gapMm = 7.5): ToolTrace[] {
  if (tools.length === 0) return [];

  const evalRotatedBounds = (poly: Point2D[], deg: number, mirrorX?: boolean) => {
    const r = (deg * Math.PI) / 180;
    const c = Math.cos(r), s = Math.sin(r);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of poly) {
      const px = mirrorX ? -p.x : p.x;
      const rx = px * c - p.y * s;
      const ry = px * s + p.y * c;
      if (rx < minX) minX = rx;
      if (rx > maxX) maxX = rx;
      if (ry < minY) minY = ry;
      if (ry > maxY) maxY = ry;
    }
    return { w: maxX - minX, h: maxY - minY };
  };

  if (tools.length === 1) {
    const t = tools[0];
    let bestDeg = 0;
    let bestCells = Infinity;
    for (const deg of [0, 90, 45, -45]) {
      const b = evalRotatedBounds(t.polygonMm, deg, t.mirrorX);
      const gx = Math.max(1, Math.ceil((b.w + 8) / 42));
      const gy = Math.max(1, Math.ceil((b.h + 8) / 42));
      const cells = gx * gy;
      if (cells < bestCells) {
        bestCells = cells;
        bestDeg = deg;
      }
    }
    return [{ ...t, offsetX: 0, offsetY: 0, rotationDeg: ((bestDeg % 360) + 360) % 360 }];
  }

  // Multi-tool shelf packing: orient each tool horizontally (w >= h), sort by height descending
  const prepped = tools.map((t) => {
    const b0 = evalRotatedBounds(t.polygonMm, 0, t.mirrorX);
    const b90 = evalRotatedBounds(t.polygonMm, 90, t.mirrorX);
    const use90 = b90.w >= b90.h && b0.h > b0.w;
    const deg = use90 ? 90 : 0;
    const b = use90 ? b90 : b0;
    return { tool: t, deg, w: b.w, h: b.h };
  });

  prepped.sort((a, b) => b.h - a.h);
  const totalArea = prepped.reduce((acc, p) => acc + (p.w + gapMm) * (p.h + gapMm), 0);
  const maxW = Math.max(...prepped.map((p) => p.w));
  // Aim for roughly square/compact Gridfinity target width
  const targetRowW = Math.max(maxW, Math.ceil(Math.sqrt(totalArea * 1.25) / 42) * 42 - 10);

  let curX = 0;
  let curY = 0;
  let rowH = 0;
  const placed: { tool: ToolTrace; deg: number; cx: number; cy: number; w: number; h: number }[] = [];

  for (const item of prepped) {
    if (curX > 0 && curX + item.w > targetRowW) {
      curX = 0;
      curY += rowH + gapMm;
      rowH = 0;
    }
    placed.push({
      tool: item.tool,
      deg: item.deg,
      cx: curX + item.w / 2,
      cy: curY + item.h / 2,
      w: item.w,
      h: item.h,
    });
    curX += item.w + gapMm;
    rowH = Math.max(rowH, item.h);
  }

  // Center the packed bounding box (not just centroids!) around (0, 0)
  const minEdgeX = Math.min(...placed.map((p) => p.cx - p.w / 2));
  const maxEdgeX = Math.max(...placed.map((p) => p.cx + p.w / 2));
  const minEdgeY = Math.min(...placed.map((p) => p.cy - p.h / 2));
  const maxEdgeY = Math.max(...placed.map((p) => p.cy + p.h / 2));
  const avgX = (minEdgeX + maxEdgeX) / 2;
  const avgY = (minEdgeY + maxEdgeY) / 2;

  return placed.map((p) => ({
    ...p.tool,
    rotationDeg: p.deg,
    offsetX: Number((p.cx - avgX).toFixed(1)),
    offsetY: Number((p.cy - avgY).toFixed(1)),
  }));
}

export interface RectifiedWorkspace {
  pose: CameraPose;
  /** Original uploaded photo canvas (kept for live manual 4-corner adjustment & bgMode switching) */
  sourceCanvas: HTMLCanvasElement;
  /** Manual corners if used, or null */
  manualCornersPx?: Point2D[];
  /** Detected background polarity */
  resolvedBgMode: 'light' | 'dark';
  /** Anti-shadow strength (0..100) */
  shadowRejection: number;
  /** Sharp-edge hysteresis closure assist for white / pastel / metallic tools on white paper */
  edgeAssist: boolean;
  /** User-clicked shadow samples to exclude across the whole ROI */
  shadowSamples: ShadowSample[];
  /** Background illumination plane + chromaticity for eyedropper sampling */
  bgStats: {
    meanL: number;
    mx: number;
    my: number;
    slopeX: number;
    slopeY: number;
    bgR: number;
    bgG: number;
    bgB: number;
  };
  /** Full rectified sheet canvas at `pxPerMm` resolution */
  sheetCanvas: HTMLCanvasElement;
  /** Cropped clean interior workspace ImageData + offsets in sheet mm */
  roiData: ImageData;
  roiOffsetMm: Point2D;
  pxPerMm: number;
  /** Foreground mask (1 = tool, 0 = background) matching roiData size */
  mask: Uint8Array;
  /** Precomputed color-difference score map (0..255) for instant live threshold sliders */
  scoreMap: Uint8Array;
  defaultThreshold: number;
  /** Auto-detected physical printer scale from the 4 A4/Letter sheet borders against the desk (if visible) */
  detectedPaperScale?: DetectedPaperScale | null;
}

/** Warp source photo to exact millimeter orthogonal sheet canvas using inverse homography. */
function warpImageToSheet(
  srcData: ImageData,
  H_sheetToImg: number[],
  paper: PaperType,
  pxPerMm: number
): HTMLCanvasElement {
  const spec = SHEETS[paper];
  const outW = Math.round(spec.widthMm * pxPerMm);
  const outH = Math.round(spec.heightMm * pxPerMm);
  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const ctx = outCanvas.getContext('2d')!;
  const outImg = ctx.createImageData(outW, outH);
  const dst = outImg.data;
  const src = srcData.data;
  const sW = srcData.width;
  const sH = srcData.height;

  const h0 = H_sheetToImg[0], h1 = H_sheetToImg[1], h2 = H_sheetToImg[2];
  const h3 = H_sheetToImg[3], h4 = H_sheetToImg[4], h5 = H_sheetToImg[5];
  const h6 = H_sheetToImg[6], h7 = H_sheetToImg[7], h8 = H_sheetToImg[8];

  for (let y = 0; y < outH; y++) {
    const ymm = y / pxPerMm;
    for (let x = 0; x < outW; x++) {
      const xmm = x / pxPerMm;
      const w = h6 * xmm + h7 * ymm + h8;
      const sx = (h0 * xmm + h1 * ymm + h2) / w;
      const sy = (h3 * xmm + h4 * ymm + h5) / w;
      const dIdx = (y * outW + x) * 4;
      if (sx >= 0 && sx < sW - 1 && sy >= 0 && sy < sH - 1) {
        const ix = sx | 0;
        const iy = sy | 0;
        const fx = sx - ix;
        const fy = sy - iy;
        const i00 = (iy * sW + ix) * 4;
        const i10 = i00 + 4;
        const i01 = i00 + sW * 4;
        const i11 = i01 + 4;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;
        dst[dIdx] = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11;
        dst[dIdx + 1] = src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11;
        dst[dIdx + 2] = src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11;
        dst[dIdx + 3] = 255;
      } else {
        dst[dIdx] = 240; dst[dIdx + 1] = 240; dst[dIdx + 2] = 240; dst[dIdx + 3] = 255;
      }
    }
  }
  ctx.putImageData(outImg, 0, 0);
  return outCanvas;
}

/**
 * Scale-Invariant (2.0 px/mm) Unified Sharp-Edge Closure + Border-Touching Seal + Region-Level Shadow Filter!
 *
 * Solves ALL hard real-world tool photography cases simultaneously without distorting colored tools:
 *  1. Border-touching tools (scissors blade tip, PS5 DualSense, TV remote touching ROI edge): seals the
 *     contact span along the border so flood-fill never leaks into the blade or controller!
 *  2. Bi-color tools (PS5 DualSense black body + white grips; Milan green handles + white polka-dot blades):
 *     unions `colorDark` with sharp edges so white parts attached to dark/colored parts close seamlessly!
 *  3. Matte curved pastel tools (Logitech rose-gold mouse) & pure-white tools (Anker charger):
 *     validates each extra region by physical interior brightness (`p50L`), internal texture (`medMag`),
 *     and outer physical rim sharpness (`rimMag65`), cleanly dropping blurry cast shadows on white paper!
 */
function buildSharpEdgeClosedMask(
  roi: ImageData,
  pxPerMm: number,
  shadowRejection: number,
  scoreMap: Uint8Array,
  defaultThreshold: number,
  forceGentle: boolean,
  bgPlane: { meanL: number; mx: number; my: number; slopeX: number; slopeY: number }
): Uint8Array {
  const { width: W, height: H, data } = roi;
  const targetPxPerMm = 2.0;
  const ds = Math.max(1, pxPerMm / targetPxPerMm);
  const sw = Math.max(32, Math.round(W / ds));
  const sh = Math.max(32, Math.round(H / ds));
  const sN = sw * sh;

  // 1. Box-average downsample RGB + color/dark foreground mask into fixed 2.0 px/mm buffers
  const rRaw = new Float32Array(sN);
  const gRaw = new Float32Array(sN);
  const bRaw = new Float32Array(sN);
  const cdInit = new Uint8Array(sN);
  for (let sy = 0; sy < sh; sy++) {
    const y0 = Math.floor(sy * ds);
    const y1 = Math.min(H, Math.max(y0 + 1, Math.floor((sy + 1) * ds)));
    for (let sx = 0; sx < sw; sx++) {
      const x0 = Math.floor(sx * ds);
      const x1 = Math.min(W, Math.max(x0 + 1, Math.floor((sx + 1) * ds)));
      let sr = 0, sg = 0, sb = 0, fg = 0, c = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * W;
        for (let x = x0; x < x1; x++) {
          const pIdx = row + x;
          const idx = pIdx * 4;
          sr += data[idx]; sg += data[idx + 1]; sb += data[idx + 2];
          if (scoreMap[pIdx] >= defaultThreshold) fg++;
          c++;
        }
      }
      const inv = 1 / Math.max(1, c);
      const sp = sy * sw + sx;
      rRaw[sp] = sr * inv;
      gRaw[sp] = sg * inv;
      bRaw[sp] = sb * inv;
      cdInit[sp] = fg * 2 >= c ? 1 : 0;
    }
  }

  // Separable box morphological helper on sw x sh binary masks
  const morphBox = (src: Uint8Array, rad: number, isDilate: boolean): Uint8Array => {
    const tmp = new Uint8Array(sN);
    const out = new Uint8Array(sN);
    const target = isDilate ? 1 : 0;
    for (let y = 0; y < sh; y++) {
      const row = y * sw;
      for (let x = 0; x < sw; x++) {
        let hit = 0;
        const x0 = Math.max(0, x - rad), x1 = Math.min(sw - 1, x + rad);
        for (let k = x0; k <= x1; k++) if (src[row + k] === target) { hit = 1; break; }
        tmp[row + x] = isDilate ? hit : 1 - hit;
      }
    }
    for (let y = 0; y < sh; y++) {
      const y0 = Math.max(0, y - rad), y1 = Math.min(sh - 1, y + rad);
      for (let x = 0; x < sw; x++) {
        let hit = 0;
        for (let k = y0; k <= y1; k++) if (tmp[k * sw + x] === target) { hit = 1; break; }
        out[y * sw + x] = isDilate ? hit : 1 - hit;
      }
    }
    return out;
  };

  // Clean downsampled color/dark foreground mask (open 1px + fill interior holes)
  let cdSmall = morphBox(cdInit, 1, false);
  cdSmall = morphBox(cdSmall, 1, true);
  cdSmall = fillInteriorHoles(cdSmall, sw, sh);

  let cdCount = 0;
  for (let i = 0; i < sN; i++) if (cdSmall[i]) cdCount++;
  const cdAreaMm2 = cdCount / (targetPxPerMm * targetPxPerMm);
  const isPaleOnly = cdAreaMm2 < 350;

  // Light 3-tap Gaussian [1, 2, 1]/4 smooth at 2 px/mm
  const smooth3 = (src: Float32Array): Float32Array => {
    const tmp = new Float32Array(sN);
    const out = new Float32Array(sN);
    for (let y = 0; y < sh; y++) {
      const row = y * sw;
      for (let x = 0; x < sw; x++) {
        const xm = Math.max(0, x - 1), xp = Math.min(sw - 1, x + 1);
        tmp[row + x] = (src[row + xm] + 2 * src[row + x] + src[row + xp]) * 0.25;
      }
    }
    for (let y = 0; y < sh; y++) {
      const ym = Math.max(0, y - 1) * sw, y0 = y * sw, yp = Math.min(sh - 1, y + 1) * sw;
      for (let x = 0; x < sw; x++) {
        out[y0 + x] = (tmp[ym + x] + 2 * tmp[y0 + x] + tmp[yp + x]) * 0.25;
      }
    }
    return out;
  };
  const rB = smooth3(rRaw);
  const gB = smooth3(gRaw);
  const bB = smooth3(bRaw);
  // Second light blur for 2 mm scale-space Sobel (captures smooth curved 3D white plastic rims like PS5 DualSense grips!)
  const rB2 = smooth3(rB);
  const gB2 = smooth3(gB);
  const bB2 = smooth3(bB);

  // 2. Multi-scale multi-channel Sobel gradient magnitude (1 mm fine + 2 mm curved-rim scale) all the way to pad = 1!
  const mag = new Float32Array(sN);
  const pad = 1;
  for (let y = pad; y < sh - pad; y++) {
    const row = y * sw;
    const canWide = y >= 2 && y < sh - 2;
    for (let x = pad; x < sw - pad; x++) {
      const p = row + x;
      let maxM = 0;
      for (const ch of [rB, gB, bB]) {
        const gx =
          -ch[p - sw - 1] + ch[p - sw + 1] -
          2 * ch[p - 1] + 2 * ch[p + 1] -
          ch[p + sw - 1] + ch[p + sw + 1];
        const gy =
          -ch[p - sw - 1] - 2 * ch[p - sw] - ch[p - sw + 1] +
          ch[p + sw - 1] + 2 * ch[p + sw] + ch[p + sw + 1];
        const m = Math.hypot(gx, gy);
        if (m > maxM) maxM = m;
      }
      if (canWide && x >= 2 && x < sw - 2) {
        const sw2 = sw * 2;
        for (const ch of [rB2, gB2, bB2]) {
          const gx =
            -ch[p - sw2 - 2] + ch[p - sw2 + 2] -
            2 * ch[p - 2] + 2 * ch[p + 2] -
            ch[p + sw2 - 2] + ch[p + sw2 + 2];
          const gy =
            -ch[p - sw2 - 2] - 2 * ch[p - sw2] - ch[p - sw2 + 2] +
            ch[p + sw2 - 2] + 2 * ch[p + sw2] + ch[p + sw2 + 2];
          const m2 = Math.hypot(gx, gy);
          if (m2 > maxM) maxM = m2;
        }
      }
      mag[p] = maxM;
    }
  }

  // 3. Hysteresis thresholding at 2.0 px/mm
  const rej = Math.max(0, Math.min(100, shadowRejection)) / 100;
  const gentle = forceGentle || isPaleOnly;
  const strongT = gentle ? 38 + rej * 24 : 46 + rej * 24;
  const weakT = gentle ? 18 + rej * 16 : 22 + rej * 18;

  const edges = new Uint8Array(sN);
  const qx = new Int32Array(sN);
  const qy = new Int32Array(sN);
  let qh = 0, qt = 0;
  for (let y = pad; y < sh - pad; y++) {
    const row = y * sw;
    for (let x = pad; x < sw - pad; x++) {
      const p = row + x;
      if (mag[p] >= strongT) {
        edges[p] = 1;
        qx[qt] = x; qy[qt] = y; qt++;
      }
    }
  }
  while (qh < qt) {
    const cx = qx[qh], cy = qy[qh]; qh++;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = cy + dy;
      if (ny < pad || ny >= sh - pad) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = cx + dx;
        if (nx < pad || nx >= sw - pad) continue;
        const np = ny * sw + nx;
        if (edges[np] === 0 && mag[np] >= weakT) {
          edges[np] = 1;
          qx[qt] = nx; qy[qt] = ny; qt++;
        }
      }
    }
  }

  // Union with color/dark mask so white grips/blades attached to dark/colored bodies form closed loops!
  for (let i = 0; i < sN; i++) {
    if (cdSmall[i]) edges[i] = 1;
  }

  // 4. Seal border-touching tools (e.g., scissor blade tip, DualSense top, TV remote touching ROI edge!)
  // Only bridges consecutive edge hits along a border separated by <= 110 px (55 mm), ignoring the 5 px corner margins
  // so stray border noise NEVER bridges across empty white paper!
  const maxSealGap = Math.round(55 * targetPxPerMm); // 110 px = 55 mm
  const cornerSkip = 5;
  const sealSpans = (hits: number[], onSeal: (a: number, b: number) => void) => {
    if (hits.length < 2) return;
    let runStart = hits[0];
    let prev = hits[0];
    for (let k = 1; k < hits.length; k++) {
      const cur = hits[k];
      if (cur - prev <= maxSealGap) {
        prev = cur;
      } else {
        if (prev > runStart) onSeal(runStart, prev);
        runStart = cur;
        prev = cur;
      }
    }
    if (prev > runStart) onSeal(runStart, prev);
  };
  // Top border
  {
    const hits: number[] = [];
    for (let x = cornerSkip; x < sw - cornerSkip; x++) {
      for (let y = 1; y <= Math.min(4, sh - 2); y++) {
        if (edges[y * sw + x]) { hits.push(x); break; }
      }
    }
    sealSpans(hits, (a, b) => {
      if (b - a < sw * 0.80) {
        for (let y = 0; y < Math.min(3, sh); y++) for (let x = a; x <= b; x++) edges[y * sw + x] = 1;
      }
    });
  }
  // Bottom border
  {
    const hits: number[] = [];
    for (let x = cornerSkip; x < sw - cornerSkip; x++) {
      for (let y = Math.max(1, sh - 5); y <= sh - 2; y++) {
        if (edges[y * sw + x]) { hits.push(x); break; }
      }
    }
    sealSpans(hits, (a, b) => {
      if (b - a < sw * 0.80) {
        for (let y = Math.max(0, sh - 3); y < sh; y++) for (let x = a; x <= b; x++) edges[y * sw + x] = 1;
      }
    });
  }
  // Left border
  {
    const hits: number[] = [];
    for (let y = cornerSkip; y < sh - cornerSkip; y++) {
      for (let x = 1; x <= Math.min(4, sw - 2); x++) {
        if (edges[y * sw + x]) { hits.push(y); break; }
      }
    }
    sealSpans(hits, (a, b) => {
      if (b - a < sh * 0.80) {
        for (let y = a; y <= b; y++) for (let x = 0; x < Math.min(3, sw); x++) edges[y * sw + x] = 1;
      }
    });
  }
  // Right border
  {
    const hits: number[] = [];
    for (let y = cornerSkip; y < sh - cornerSkip; y++) {
      for (let x = Math.max(1, sw - 5); x <= sw - 2; x++) {
        if (edges[y * sw + x]) { hits.push(y); break; }
      }
    }
    sealSpans(hits, (a, b) => {
      if (b - a < sh * 0.80) {
        for (let y = a; y <= b; y++) for (let x = Math.max(0, sw - 3); x < sw; x++) edges[y * sw + x] = 1;
      }
    });
  }

  // 5. Close small perimeter gaps -> flood-fill interiors -> erode back -> open thin shadow whiskers
  const rClose = gentle ? 4 : 3;
  const rOpen = 3;
  const closed = morphBox(edges, rClose, true);
  let edgeFilled = fillInteriorHoles(closed, sw, sh);
  edgeFilled = morphBox(edgeFilled, rClose, false);
  edgeFilled = morphBox(edgeFilled, rOpen, false);
  edgeFilled = morphBox(edgeFilled, rOpen, true);

  // 6. Region-level physical validation of EXTRA regions outside colorDark!
  // Keeps whole white/pastel/metallic/patterned regions intact (ZERO chewed wedges!) while dropping cast shadows!
  let acceptedSmall: Uint8Array;
  if (forceGentle) {
    acceptedSmall = edgeFilled;
  } else {
    const cdDil = morphBox(cdSmall, 2, true);
    const extraRaw = new Uint8Array(sN);
    for (let i = 0; i < sN; i++) {
      extraRaw[i] = edgeFilled[i] && !cdDil[i] ? 1 : 0;
    }
    let extraClean = morphBox(extraRaw, 1, false);
    extraClean = morphBox(extraClean, 1, true);

    const efErode = morphBox(edgeFilled, 2, false);
    const efRim = new Uint8Array(sN);
    for (let i = 0; i < sN; i++) {
      efRim[i] = edgeFilled[i] && !efErode[i] ? 1 : 0;
    }

    const { meanL, mx, my, slopeX, slopeY } = bgPlane;
    const labels = new Int32Array(sN);
    const compPx = new Int32Array(sN);
    acceptedSmall = new Uint8Array(sN);
    let curLab = 0;

    const percentile = (arr: number[], q: number): number => {
      if (arr.length === 0) return 0;
      arr.sort((a, b) => a - b);
      const idx = Math.min(arr.length - 1, Math.max(0, Math.floor(q * (arr.length - 1))));
      return arr[idx];
    };

    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const p0 = y * sw + x;
        if (!extraClean[p0] || labels[p0]) continue;
        curLab++;
        let hq = 0, tq = 0;
        qx[tq] = x; qy[tq] = y; tq++;
        labels[p0] = curLab;
        let minCx = x, maxCx = x, minCy = y, maxCy = y;

        while (hq < tq) {
          const cx = qx[hq], cy = qy[hq];
          compPx[hq] = cy * sw + cx;
          hq++;
          if (cx < minCx) minCx = cx;
          if (cx > maxCx) maxCx = cx;
          if (cy < minCy) minCy = cy;
          if (cy > maxCy) maxCy = cy;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= sh) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = cx + dx;
              if (nx < 0 || nx >= sw) continue;
              const np = ny * sw + nx;
              if (extraClean[np] && !labels[np]) {
                labels[np] = curLab;
                qx[tq] = nx; qy[tq] = ny; tq++;
              }
            }
          }
        }

        const areaMm2 = tq / (targetPxPerMm * targetPxPerMm);
        if (areaMm2 < 45) continue;

        // Collect strictly interior pixels (eroded 2px from component edge, fallback 1px, fallback all)
        const collectInner = (rad: number): number[] => {
          const pts: number[] = [];
          for (let k = 0; k < tq; k++) {
            const p = compPx[k];
            const py = (p / sw) | 0;
            const px = p - py * sw;
            let ok = true;
            if (rad > 0) {
              for (let dy = -rad; dy <= rad && ok; dy++) {
                const ny = py + dy;
                if (ny < 0 || ny >= sh) { ok = false; break; }
                const nRow = ny * sw;
                for (let dx = -rad; dx <= rad; dx++) {
                  const nx = px + dx;
                  if (nx < 0 || nx >= sw || labels[nRow + nx] !== curLab) { ok = false; break; }
                }
              }
            }
            if (ok) pts.push(p);
          }
          return pts;
        };

        let innerPts = collectInner(2);
        if (innerPts.length < 15) innerPts = collectInner(1);
        if (innerPts.length < 8) innerPts = collectInner(0);

        const lRatios: number[] = [];
        const mags: number[] = [];
        for (const p of innerPts) {
          const py = (p / sw) | 0;
          const px = p - py * sw;
          const fx = (px + 0.5) * ds;
          const fy = (py + 0.5) * ds;
          const expectedL = Math.max(40, Math.min(255, meanL + slopeX * (fx - mx) + slopeY * (fy - my)));
          const l = 0.299 * rRaw[p] + 0.587 * gRaw[p] + 0.114 * bRaw[p];
          lRatios.push(l / expectedL);
          mags.push(mag[p]);
        }
        const p50L = percentile(lRatios, 0.5);
        const medMag = percentile(mags, 0.5);

        // Measure outer physical rim sharpness where this component meets the paper (outside colorDark!)
        const rimMags: number[] = [];
        const rx0 = Math.max(0, minCx - 2), rx1 = Math.min(sw - 1, maxCx + 2);
        const ry0 = Math.max(0, minCy - 2), ry1 = Math.min(sh - 1, maxCy + 2);
        for (let py = ry0; py <= ry1; py++) {
          const row = py * sw;
          for (let px = rx0; px <= rx1; px++) {
            const p = row + px;
            if (!efRim[p] || cdDil[p]) continue;
            let touches = false;
            for (let dy = -2; dy <= 2 && !touches; dy++) {
              const ny = py + dy;
              if (ny < 0 || ny >= sh) continue;
              const nRow = ny * sw;
              for (let dx = -2; dx <= 2; dx++) {
                const nx = px + dx;
                if (nx >= 0 && nx < sw && labels[nRow + nx] === curLab) { touches = true; break; }
              }
            }
            if (touches) rimMags.push(mag[p]);
          }
        }
        const rimMag65 = rimMags.length >= 6 ? percentile(rimMags, 0.65) : 0;

        // Accept genuine physical tool surfaces:
        //  (a) Large bright white/pastel plastic (Anker charger, DualSense white grip, bright mouse)
        //  (b) Large high-texture patterned/metallic surface (Milan polka-dot scissor blade)
        //  (c) Large matte curved plastic enclosed by a razor-sharp physical outer rim (rose-gold mouse shaded side)
        //  (d) Smaller pure-white bright component brighter than paper (DualSense touchpad / corner)
        const kept =
          (areaMm2 >= 120 && (p50L >= 0.87 || medMag >= 55 || rimMag65 >= 78)) ||
          (areaMm2 >= 65 && p50L >= 0.99);

        if (kept) {
          // Bridge back cleanly across the 2-3 px dilation gap into colorDark inside edgeFilled
          const bx0 = Math.max(0, minCx - 3), bx1 = Math.min(sw - 1, maxCx + 3);
          const by0 = Math.max(0, minCy - 3), by1 = Math.min(sh - 1, maxCy + 3);
          for (let py = by0; py <= by1; py++) {
            const row = py * sw;
            for (let px = bx0; px <= bx1; px++) {
              const p = row + px;
              if (!edgeFilled[p]) continue;
              for (let dy = -3; dy <= 3; dy++) {
                const ny = py + dy;
                if (ny < 0 || ny >= sh) continue;
                const nRow = ny * sw;
                for (let dx = -3; dx <= 3; dx++) {
                  const nx = px + dx;
                  if (nx >= 0 && nx < sw && labels[nRow + nx] === curLab) {
                    acceptedSmall[p] = 1;
                    dy = 4; // break outer
                    break;
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // Upsample cleanly back to full W x H ROI
  const full = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const sy = Math.min(sh - 1, Math.floor(y / ds));
    const sRow = sy * sw;
    const dRow = y * W;
    for (let x = 0; x < W; x++) {
      const sx = Math.min(sw - 1, Math.floor(x / ds));
      full[dRow + x] = acceptedSmall[sRow + sx];
    }
  }
  return full;
}

/**
 * Illumination-invariant chromaticity + Planckian warm/cool shadow discount + non-linear shadow knee
 * + gradient-weighted auto-threshold + sharp-edge hysteresis closure (white/pastel tools) + shadow eyedropper!
 */
function buildScoreMap(
  roi: ImageData,
  pxPerMm: number,
  bgMode: BgMode = 'auto',
  shadowRejection = 65,
  shadowSamples: ShadowSample[] = [],
  edgeAssist = true
): {
  scoreMap: Uint8Array;
  defaultThreshold: number;
  resolvedBgMode: 'light' | 'dark';
  bgStats: RectifiedWorkspace['bgStats'];
} {
  const { width: W, height: H, data } = roi;
  const border = Math.max(6, Math.round(2.5 * pxPerMm));

  // Collect border samples and filter out darker shadow outliers (keep top 65% brightest for light paper!)
  const borderPts: { x: number; y: number; r: number; g: number; b: number; L: number }[] = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (y >= border && y < H - border && x >= border && x < W - border) continue;
      const idx = (y * W + x) * 4;
      const r = data[idx], g = data[idx + 1], b = data[idx + 2];
      const L = 0.299 * r + 0.587 * g + 0.114 * b;
      borderPts.push({ x, y, r, g, b, L });
    }
  }

  // Initial median L decides light vs dark mat cleanly
  const sortedL = borderPts.map((p) => p.L).sort((a, b) => a - b);
  const medianL = sortedL[Math.floor(sortedL.length * 0.5)] ?? 220;
  const resolvedBgMode: 'light' | 'dark' = bgMode === 'auto' ? (medianL < 125 ? 'dark' : 'light') : bgMode;

  // Use clean lit paper pixels (above 35th percentile for light paper, or below 65th for dark mat)
  const cutoffL =
    resolvedBgMode === 'light'
      ? sortedL[Math.floor(sortedL.length * 0.35)] ?? medianL
      : sortedL[Math.floor(sortedL.length * 0.65)] ?? medianL;

  let sumX = 0, sumY = 0, sumXX = 0, sumYY = 0, sumL = 0, sumXL = 0, sumYL = 0;
  let sumR = 0, sumG = 0, sumB = 0, n = 0;
  for (const p of borderPts) {
    if (resolvedBgMode === 'light' ? p.L < cutoffL : p.L > cutoffL) continue;
    sumX += p.x; sumY += p.y; sumXX += p.x * p.x; sumYY += p.y * p.y;
    sumL += p.L; sumXL += p.x * p.L; sumYL += p.y * p.L;
    sumR += p.r; sumG += p.g; sumB += p.b;
    n++;
  }
  const cnt = Math.max(1, n);
  const meanL = sumL / cnt;
  const mx = sumX / cnt;
  const my = sumY / cnt;
  const vx = sumXX / cnt - mx * mx;
  const vy = sumYY / cnt - my * my;
  const slopeX = vx > 1 ? (sumXL / cnt - mx * meanL) / vx : 0;
  const slopeY = vy > 1 ? (sumYL / cnt - my * meanL) / vy : 0;

  const avgR = sumR / cnt, avgG = sumG / cnt, avgB = sumB / cnt;
  const bgSum = avgR + avgG + avgB + 1;
  const bgR = avgR / bgSum;
  const bgG = avgG / bgSum;
  const bgB = avgB / bgSum;

  // Precompute luminance plane for fast Sobel gradient (sharp physical edges vs blurry shadows)
  const lum = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const k = i * 4;
    lum[i] = 0.299 * data[k] + 0.587 * data[k + 1] + 0.114 * data[k + 2];
  }

  const rej = Math.max(0, Math.min(100, shadowRejection)) / 100;
  // Shadow knee: at rej=0 -> 0.08; at rej=0.65 -> 0.41 (rejects up to 41% indoor cast shadows); at rej=1.0 -> 0.56!
  const shadowKnee = 0.08 + rej * 0.50;

  const scoreMap = new Uint8Array(W * H);
  const edgeWeightedHist = new Float64Array(256);

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const pIdx = y * W + x;
      const idx = pIdx * 4;
      const r = data[idx], g = data[idx + 1], b = data[idx + 2];
      const L = lum[pIdx];
      const expectedL = Math.max(30, Math.min(255, meanL + slopeX * (x - mx) + slopeY * (y - my)));

      // 1. Illumination-invariant normalized chromaticity difference
      const sum = r + g + b + 3;
      const nr = (r + 1) / sum;
      const ng = (g + 1) / sum;
      const nb = (b + 1) / sum;
      let dr = nr - bgR;
      const dg = ng - bgG;
      let db = nb - bgB;

      // 2. Relative darkness ratio (independent of absolute room brightness!)
      const relDark =
        resolvedBgMode === 'dark'
          ? Math.max(0, (L - expectedL) / Math.max(35, 255 - expectedL))
          : Math.max(0, (expectedL - L) / Math.max(40, expectedL));

      // Discount BOTH cool-blue AND warm-amber dual-illuminant Planckian cast shadows!
      // When paper is lit by mixed daylight + indoor bulb/wood bounce, shadows shift strictly along (+R,-B) or (-R,+B)
      // with near-zero green-magenta shift (|dg| < 0.018) and modest magnitude (<= 0.068).
      if (
        resolvedBgMode === 'light' &&
        rej > 0.15 &&
        dr * db <= 0.0001 &&
        Math.abs(dg) < 0.018 &&
        Math.abs(dr) < 0.068 &&
        Math.abs(db) < 0.068 &&
        relDark < shadowKnee + 0.1
      ) {
        const planckMag = Math.min(Math.abs(dr), Math.abs(db));
        const damp = planckMag * (0.88 * rej);
        dr -= Math.sign(dr) * damp;
        db -= Math.sign(db) * damp;
      }

      // Attenuate noisy chromaticity on very dark pixels & ignore subtle color-bounce glow on lit paper (L > expectedL)
      const chromaTrust = Math.min(1, sum / 110);
      let chromaDist = Math.hypot(dr, dg, db) * chromaTrust;
      if (resolvedBgMode === 'light' && L > expectedL + 4 && chromaDist < 0.075) {
        chromaDist *= 0.25;
      }
      // Scale chromaticity into 0..255 score (a colored tool easily hits 85..255, dual-illuminant shadow stays < 22!)
      const chromaScore = Math.min(255, Math.max(0, (chromaDist - 0.014) * 1600));

      // 3. Check user-clicked shadow eyedropper exclusions!
      let excludedBySample = false;
      if (shadowSamples.length > 0 && chromaScore < 85) {
        for (const smp of shadowSamples) {
          const cDist = Math.hypot(nr - smp.nr, ng - smp.ng, nb - smp.nb);
          if (cDist < 0.036 && relDark <= smp.relDark + 0.085) {
            excludedBySample = true;
            break;
          }
        }
      }

      let darkScore = 0;
      if (!excludedBySample) {
        if (relDark <= shadowKnee) {
          // Strongly suppress soft/medium cast shadows in the gray penumbra zone
          const ratio = relDark / Math.max(0.05, shadowKnee);
          darkScore = Math.pow(ratio, 2.7) * 32;
        } else {
          // Steep ramp for genuine dark/gray/black tools darker than shadow ceiling
          darkScore = 32 + ((relDark - shadowKnee) / Math.max(0.18, 0.42 - 0.12 * rej)) * 223;
        }
      }

      // Combine: chromaticity bypasses shadow knee so bright colored tools NEVER vanish!
      const rawScore = excludedBySample ? Math.min(28, chromaScore * 0.45) : Math.max(chromaScore, darkScore);
      const s = Math.min(255, Math.max(0, Math.round(rawScore)));
      scoreMap[pIdx] = s;

      // Fast Sobel gradient for edge-weighted Otsu threshold (locks onto sharp tool edges, ignores soft shadows!)
      let grad = 0;
      if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
        const gx =
          -lum[pIdx - W - 1] + lum[pIdx - W + 1] -
          2 * lum[pIdx - 1] + 2 * lum[pIdx + 1] -
          lum[pIdx + W - 1] + lum[pIdx + W + 1];
        const gy =
          -lum[pIdx - W - 1] - 2 * lum[pIdx - W] - lum[pIdx - W + 1] +
          lum[pIdx + W - 1] + 2 * lum[pIdx + W] + lum[pIdx + W + 1];
        grad = Math.abs(gx) + Math.abs(gy);
      }
      // Cap histogram score at 120 so bright colored handles (255) never drag Otsu above silver metallic blades (~80)!
      edgeWeightedHist[Math.min(120, s)] += 1 + Math.min(18, grad * 0.08);
    }
  }

  // Edge-weighted Otsu threshold on scoreMap (shadow knee already suppresses cast shadows <= 32)
  let totalW = 0, sumAll = 0;
  for (let i = 0; i <= 120; i++) {
    totalW += edgeWeightedHist[i];
    sumAll += i * edgeWeightedHist[i];
  }
  let wB = 0, sumB_o = 0, maxVar = -1, bestT = 54;
  for (let t = 36; t <= 92; t++) {
    wB += edgeWeightedHist[t];
    if (wB <= 0) continue;
    const wF = totalW - wB;
    if (wF <= 0) break;
    sumB_o += t * edgeWeightedHist[t];
    const mB = sumB_o / wB;
    const mF = (sumAll - sumB_o) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > maxVar) {
      maxVar = v;
      bestT = t;
    }
  }

  const defaultThreshold = Math.max(44, Math.min(72, bestT));

  // Unified scale-invariant sharp-edge closure + border-touch seal + region-level shadow classifier:
  // Handles pure white (Anker), bi-color (PS5 DualSense, polka-dot Milan scissors), pastel (rose-gold mouse),
  // and border-touching tools while keeping colored tools (blue clothespin) 100% shadow-free!
  if (edgeAssist || resolvedBgMode === 'light') {
    const edgeMask = buildSharpEdgeClosedMask(
      roi,
      pxPerMm,
      shadowRejection,
      scoreMap,
      defaultThreshold,
      edgeAssist,
      { meanL, mx, my, slopeX, slopeY }
    );
    for (let i = 0; i < W * H; i++) {
      if (edgeMask[i] && scoreMap[i] < 135) {
        scoreMap[i] = 135;
      }
    }
  }

  return {
    scoreMap,
    defaultThreshold,
    resolvedBgMode,
    bgStats: { meanL, mx, my, slopeX, slopeY, bgR, bgG, bgB },
  };
}

/** Sample a 9×9 patch on the rectified ROI where the user clicked a cast shadow! */
export function sampleShadowAtRoiPixel(ws: RectifiedWorkspace, px: number, py: number): ShadowSample {
  const { width: W, height: H, data } = ws.roiData;
  const { meanL, mx, my, slopeX, slopeY } = ws.bgStats;
  const rad = 4;
  let sumNr = 0, sumNg = 0, sumNb = 0, maxRelDark = 0, sumRelDark = 0, cnt = 0;

  for (let y = Math.max(0, py - rad); y <= Math.min(H - 1, py + rad); y++) {
    for (let x = Math.max(0, px - rad); x <= Math.min(W - 1, px + rad); x++) {
      const idx = (y * W + x) * 4;
      const r = data[idx], g = data[idx + 1], b = data[idx + 2];
      const sum = r + g + b + 3;
      sumNr += (r + 1) / sum;
      sumNg += (g + 1) / sum;
      sumNb += (b + 1) / sum;
      const L = 0.299 * r + 0.587 * g + 0.114 * b;
      const expectedL = Math.max(30, Math.min(255, meanL + slopeX * (x - mx) + slopeY * (y - my)));
      const rd =
        ws.resolvedBgMode === 'dark'
          ? Math.max(0, (L - expectedL) / Math.max(35, 255 - expectedL))
          : Math.max(0, (expectedL - L) / Math.max(40, expectedL));
      sumRelDark += rd;
      if (rd > maxRelDark) maxRelDark = rd;
      cnt++;
    }
  }
  const n = Math.max(1, cnt);
  return {
    nr: sumNr / n,
    ng: sumNg / n,
    nb: sumNb / n,
    // Blend mean and 90% max so slightly darker neighboring pixels in the same shadow vanish too
    relDark: (sumRelDark / n) * 0.5 + maxRelDark * 0.5,
  };
}

/** Fill enclosed interior holes (e.g., shiny specular highlights inside metallic tools) while keeping exterior shadows out! */
function fillInteriorHoles(mask: Uint8Array, W: number, H: number): Uint8Array {
  const visited = new Uint8Array(W * H);
  const qx = new Int32Array(W * H);
  const qy = new Int32Array(W * H);
  let qh = 0, qt = 0;

  const enqueue = (x: number, y: number) => {
    const p = y * W + x;
    if (mask[p] === 0 && visited[p] === 0) {
      visited[p] = 1;
      qx[qt] = x; qy[qt] = y; qt++;
    }
  };

  for (let x = 0; x < W; x++) { enqueue(x, 0); enqueue(x, H - 1); }
  for (let y = 0; y < H; y++) { enqueue(0, y); enqueue(W - 1, y); }

  while (qh < qt) {
    const cx = qx[qh], cy = qy[qh]; qh++;
    if (cx > 0) enqueue(cx - 1, cy);
    if (cx < W - 1) enqueue(cx + 1, cy);
    if (cy > 0) enqueue(cx, cy - 1);
    if (cy < H - 1) enqueue(cx, cy + 1);
  }

  const out = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    out[i] = visited[i] ? 0 : 1;
  }
  return out;
}

export function thresholdAndCleanMask(scoreMap: Uint8Array, W: number, H: number, threshold: number): Uint8Array {
  const m = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) m[i] = scoreMap[i] >= threshold ? 1 : 0;

  const morph = (src: Uint8Array, rad: number, isDilate: boolean): Uint8Array => {
    const tmp = new Uint8Array(W * H);
    const out = new Uint8Array(W * H);
    const target = isDilate ? 1 : 0;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        let hit = 0;
        const x0 = Math.max(0, x - rad), x1 = Math.min(W - 1, x + rad);
        for (let k = x0; k <= x1; k++) if (src[row + k] === target) { hit = 1; break; }
        tmp[row + x] = isDilate ? hit : 1 - hit;
      }
    }
    for (let y = 0; y < H; y++) {
      const y0 = Math.max(0, y - rad), y1 = Math.min(H - 1, y + rad);
      for (let x = 0; x < W; x++) {
        let hit = 0;
        for (let k = y0; k <= y1; k++) if (tmp[k * W + x] === target) { hit = 1; break; }
        out[y * W + x] = isDilate ? hit : 1 - hit;
      }
    }
    return out;
  };

  // Close tiny gaps, open thin shadow wisps, then fill interior specular glints!
  let clean = morph(m, 2, true);
  clean = morph(clean, 2, false);
  clean = morph(clean, 2, false);
  clean = morph(clean, 2, true);
  clean = fillInteriorHoles(clean, W, H);
  return clean;
}

/** Extract external contour polygons (in ROI pixel coordinates) via Moore-Neighbor tracing. */
export function extractContoursFromMask(mask: Uint8Array, W: number, H: number, minAreaPx: number): Point2D[][] {
  // Label connected components and trace outer boundary of each large component
  const labels = new Int32Array(W * H);
  const qx = new Int32Array(W * H);
  const qy = new Int32Array(W * H);
  let curLabel = 0;
  const contours: Point2D[][] = [];

  const dirs = [
    [1, 0], [1, 1], [0, 1], [-1, 1],
    [-1, 0], [-1, -1], [0, -1], [1, -1],
  ];

  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const p0 = y * W + x;
      if (mask[p0] === 0 || labels[p0] !== 0) continue;

      curLabel++;
      let qh = 0, qt = 0;
      qx[qt] = x; qy[qt] = y; qt++;
      labels[p0] = curLabel;
      while (qh < qt) {
        const cx = qx[qh], cy = qy[qh]; qh++;
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const nx = cx + dx, ny = cy + dy;
          if (nx < 1 || nx >= W - 1 || ny < 1 || ny >= H - 1) continue;
          const np = ny * W + nx;
          if (mask[np] === 1 && labels[np] === 0) {
            labels[np] = curLabel;
            qx[qt] = nx; qy[qt] = ny; qt++;
          }
        }
      }
      if (qt < minAreaPx) continue;

      // Moore-neighbor trace starting from top-leftmost pixel (x, y)
      const poly: Point2D[] = [];
      let bx = x, by = y;
      let backDir = 6; // entered from above (N) -> wait: scanned left-to-right, so (x-1, y) is 0 -> W = dir 4
      backDir = 4;
      const maxSteps = Math.min(20000, qt * 4 + 100);
      for (let step = 0; step < maxSteps; step++) {
        poly.push({ x: bx, y: by });
        let found = false;
        const startDir = (backDir + 1) % 8;
        for (let k = 0; k < 8; k++) {
          const d = (startDir + k) % 8;
          const nx = bx + dirs[d][0];
          const ny = by + dirs[d][1];
          if (labels[ny * W + nx] === curLabel) {
            backDir = (d + 4) % 8;
            bx = nx;
            by = ny;
            found = true;
            break;
          }
        }
        if (!found || (bx === x && by === y && step > 2)) break;
      }
      if (poly.length >= 6) contours.push(poly);
    }
  }
  return contours;
}

/**
 * Auto-detect 2D printer scaling (e.g. 97.7% shrink when printer driver applied "Fit to Page")
 * by scanning the 4 physical paper-to-table borders in ArUco-calibrated sheet coordinates!
 * Only returns a result when both X and Y paper edges have clear contrast (>= 22 lum) and agree within 3.5%.
 */
function detectAutoPaperScale(
  srcData: ImageData,
  H_sheetToImg: number[],
  paper: PaperType
): DetectedPaperScale | null {
  const spec = SHEETS[paper];
  const { width: sW, height: sH, data } = srcData;
  const h0 = H_sheetToImg[0], h1 = H_sheetToImg[1], h2 = H_sheetToImg[2];
  const h3 = H_sheetToImg[3], h4 = H_sheetToImg[4], h5 = H_sheetToImg[5];
  const h6 = H_sheetToImg[6], h7 = H_sheetToImg[7], h8 = H_sheetToImg[8];

  const sampleLum = (xmm: number, ymm: number): number | null => {
    const w = h6 * xmm + h7 * ymm + h8;
    if (Math.abs(w) < 1e-6) return null;
    const sx = Math.round((h0 * xmm + h1 * ymm + h2) / w);
    const sy = Math.round((h3 * xmm + h4 * ymm + h5) / w);
    if (sx < 1 || sx >= sW - 1 || sy < 1 || sy >= sH - 1) return null;
    const idx = (sy * sW + sx) * 4;
    return 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
  };

  const median = (arr: number[]): number => {
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };

  const findEdge = (
    fixedStart: number,
    fixedEnd: number,
    fixedSteps: number,
    scanStart: number,
    scanEnd: number,
    scanSteps: number,
    isHoriz: boolean
  ): number | null => {
    const hits: number[] = [];
    for (let fi = 0; fi < fixedSteps; fi++) {
      const fix = fixedStart + ((fixedEnd - fixedStart) * fi) / Math.max(1, fixedSteps - 1);
      const vals: number[] = [];
      let ok = true;
      for (let si = 0; si < scanSteps; si++) {
        const sc = scanStart + ((scanEnd - scanStart) * si) / Math.max(1, scanSteps - 1);
        const lum = isHoriz ? sampleLum(sc, fix) : sampleLum(fix, sc);
        if (lum === null) {
          ok = false;
          break;
        }
        vals.push(lum);
      }
      if (!ok || vals.length < 16) continue;
      const paperL = median(vals.slice(0, 8));
      const deskL = median(vals.slice(-8));
      if (paperL - deskL < 22) continue;
      const midL = 0.5 * (paperL + deskL);
      for (let k = 2; k < vals.length - 1; k++) {
        if (vals[k] >= midL && vals[k + 1] < midL) {
          const frac = (vals[k] - midL) / Math.max(1e-3, vals[k] - vals[k + 1]);
          const sc0 = scanStart + ((scanEnd - scanStart) * k) / Math.max(1, scanSteps - 1);
          const sc1 = scanStart + ((scanEnd - scanStart) * (k + 1)) / Math.max(1, scanSteps - 1);
          hits.push(sc0 + frac * (sc1 - sc0));
          break;
        }
      }
    }
    return hits.length >= 6 ? median(hits) : null;
  };

  const leftX = findEdge(55, spec.heightMm - 55, 22, 8, -16, 49, true);
  const rightX = findEdge(55, spec.heightMm - 55, 22, spec.widthMm - 8, spec.widthMm + 16, 49, true);
  const topY = findEdge(55, spec.widthMm - 55, 18, 8, -18, 53, false);
  const botY = findEdge(55, spec.widthMm - 55, 18, spec.heightMm - 8, spec.heightMm + 18, 53, false);

  if (leftX === null || rightX === null || topY === null || botY === null) return null;
  const wNom = rightX - leftX;
  const hNom = botY - topY;
  if (wNom <= 0 || hNom <= 0) return null;

  const scaleX = spec.widthMm / wNom;
  const scaleY = spec.heightMm / hNom;
  if (scaleX < 0.88 || scaleX > 1.06 || scaleY < 0.88 || scaleY > 1.06) return null;
  if (Math.abs(scaleX - scaleY) > 0.035) return null;

  const scale = (scaleX + scaleY) / 2;
  return {
    scale,
    barMm: Number((scale * 100).toFixed(1)),
    scaleX,
    scaleY,
  };
}

/** Point-in-polygon test (ray casting) to assign detected interior holes to their parent tool contour. */
function pointInPoly(pt: Point2D, poly: Point2D[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y;
    const xj = poly[j].x, yj = poly[j].y;
    if ((yi > pt.y) !== (yj > pt.y) && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-9) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

/**
 * Calibrate & rectify an uploaded photo (auto ArUco detection, or manual 4-corner fallback!).
 */
export function calibrateAndRectifyPhoto(
  sourceCanvas: HTMLCanvasElement,
  paper: PaperType,
  manualCornersPx?: Point2D[],
  pxPerMm = 4.5,
  bgMode: BgMode = 'auto',
  shadowRejection = 65,
  edgeAssist = false
): RectifiedWorkspace {
  const ctx = sourceCanvas.getContext('2d')!;
  const imgData = ctx.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  const spec = SHEETS[paper];

  let srcSheetPts: Point2D[] = [];
  let dstImgPts: Point2D[] = [];
  let mode: 'aruco' | 'manual_corners' = 'aruco';
  let markersFound = 0;

  if (!manualCornersPx) {
    const detected = detectArucoMarkers(imgData);
    markersFound = detected.length;
    // 3 or 4 markers give 12-16 exact corner correspondences -> rock-solid even if 1 corner is partially occluded!
    if (detected.length >= 3) {
      for (const mk of detected) {
        const refCorners = getMarkerCornersMm(paper, mk.id);
        for (let i = 0; i < 4; i++) {
          srcSheetPts.push(refCorners[i]);
          dstImgPts.push(mk.corners[i]);
        }
      }
    }
  }

  if (srcSheetPts.length < 4) {
    mode = 'manual_corners';
    srcSheetPts = [
      { x: 0, y: 0 },
      { x: spec.widthMm, y: 0 },
      { x: spec.widthMm, y: spec.heightMm },
      { x: 0, y: spec.heightMm },
    ];
    dstImgPts =
      manualCornersPx && manualCornersPx.length === 4
        ? manualCornersPx
        : [
            { x: sourceCanvas.width * 0.1, y: sourceCanvas.height * 0.08 },
            { x: sourceCanvas.width * 0.9, y: sourceCanvas.height * 0.08 },
            { x: sourceCanvas.width * 0.9, y: sourceCanvas.height * 0.92 },
            { x: sourceCanvas.width * 0.1, y: sourceCanvas.height * 0.92 },
          ];
  }

  const H_sheetToImg = computeHomography(srcSheetPts, dstImgPts);
  if (!H_sheetToImg) throw new Error('No se pudo calcular la homografía de perspectiva.');

  const pose = estimateCameraPoseFromHomography(
    H_sheetToImg,
    sourceCanvas.width,
    sourceCanvas.height,
    mode,
    markersFound
  );

  const detectedPaperScale = mode === 'aruco' ? detectAutoPaperScale(imgData, H_sheetToImg, paper) : null;
  const sheetCanvas = warpImageToSheet(imgData, H_sheetToImg, paper, pxPerMm);
  const padY = spec.marginMm + spec.markerSizeMm + 4;
  const padX = spec.marginMm + 3;
  const rx = Math.round(padX * pxPerMm);
  const ry = Math.round(padY * pxPerMm);
  const rw = Math.round((spec.widthMm - 2 * padX) * pxPerMm);
  const rh = Math.round((spec.heightMm - 2 * padY) * pxPerMm);

  const roiData = sheetCanvas.getContext('2d')!.getImageData(rx, ry, rw, rh);
  const { scoreMap, defaultThreshold, resolvedBgMode, bgStats } = buildScoreMap(
    roiData,
    pxPerMm,
    bgMode,
    shadowRejection,
    [],
    edgeAssist
  );
  const mask = thresholdAndCleanMask(scoreMap, rw, rh, defaultThreshold);

  return {
    pose,
    sourceCanvas,
    manualCornersPx,
    resolvedBgMode,
    shadowRejection,
    edgeAssist,
    shadowSamples: [],
    bgStats,
    sheetCanvas,
    roiData,
    roiOffsetMm: { x: padX, y: padY },
    pxPerMm,
    mask,
    scoreMap,
    defaultThreshold,
    detectedPaperScale,
  };
}

/** Re-score existing rectified ROI when user changes Light/Dark mat mode, Anti-Shadow slider, Edge Assist, or Shadow Eyedropper picks. */
export function rescoreWorkspaceBg(
  ws: RectifiedWorkspace,
  bgMode: BgMode,
  shadowRejection = ws.shadowRejection,
  shadowSamples = ws.shadowSamples,
  edgeAssist = ws.edgeAssist
): RectifiedWorkspace {
  const { scoreMap, defaultThreshold, resolvedBgMode, bgStats } = buildScoreMap(
    ws.roiData,
    ws.pxPerMm,
    bgMode,
    shadowRejection,
    shadowSamples,
    edgeAssist
  );
  const mask = thresholdAndCleanMask(scoreMap, ws.roiData.width, ws.roiData.height, defaultThreshold);
  return { ...ws, scoreMap, defaultThreshold, resolvedBgMode, bgStats, shadowRejection, edgeAssist, shadowSamples, mask };
}

/** Convert current binary mask into clean parallax-corrected & printer-scale-calibrated ToolTrace objects. */
export function extractToolsFromWorkspace(
  ws: RectifiedWorkspace,
  objectHeightMm: number,
  parallaxRatio: number,
  simplifyEpsMm = 0.55,
  paperScale = 1.0,
  contourMode: ContourSnapMode = 'free'
): ToolTrace[] {
  const s = Math.max(0.5, Math.min(1.5, paperScale));
  const { width: W, height: H } = ws.roiData;
  const minAreaPx = Math.round(70 * ws.pxPerMm * ws.pxPerMm);
  const rawContours = extractContoursFromMask(ws.mask, W, H, minAreaPx);

  // Extract genuine large interior holes (area >= 75 mm², e.g. scissor finger rings!) that sit inside ws.mask
  // while scoring below threshold in ws.scoreMap (so white solid tools are NEVER falsely pierced!)
  const holeMask = new Uint8Array(W * H);
  const holeThresh = Math.max(18, Math.round(ws.defaultThreshold * 0.85));
  for (let i = 0; i < W * H; i++) {
    if (ws.mask[i] === 1 && ws.scoreMap[i] < holeThresh) {
      holeMask[i] = 1;
    }
  }
  const minHolePx = Math.round(75 * ws.pxPerMm * ws.pxPerMm);
  const rawHoleContours = extractContoursFromMask(holeMask, W, H, minHolePx);
  const holeSheetPolys: { sheetPts: Point2D[]; centroidPx: Point2D }[] = [];
  for (const hc of rawHoleContours) {
    const simpH = simplifyClosedPolygon(hc, simplifyEpsMm * ws.pxPerMm);
    if (simpH.length < 3) continue;
    let hx = 0, hy = 0;
    for (const p of simpH) { hx += p.x; hy += p.y; }
    hx /= simpH.length; hy /= simpH.length;
    holeSheetPolys.push({
      centroidPx: { x: hx, y: hy },
      sheetPts: simpH.map((p) => ({
        x: ws.roiOffsetMm.x + p.x / ws.pxPerMm,
        y: ws.roiOffsetMm.y + p.y / ws.pxPerMm,
      })),
    });
  }

  const traces: ToolTrace[] = [];
  rawContours.forEach((cnt, idx) => {
    const simpPx = simplifyClosedPolygon(cnt, simplifyEpsMm * ws.pxPerMm);
    if (simpPx.length < 3) return;
    // Convert ROI px -> nominal sheet mm
    const sheetPts: Point2D[] = simpPx.map((p) => ({
      x: ws.roiOffsetMm.x + p.x / ws.pxPerMm,
      y: ws.roiOffsetMm.y + p.y / ws.pxPerMm,
    }));

    const { corrected, maxShiftMm } = applyParallaxToPolygon(
      sheetPts,
      ws.pose,
      objectHeightMm * parallaxRatio,
      s
    );

    // Center corrected polygon and apply exact physical paper scale factor (measuredBarMm / 100)
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of corrected) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;

    const baseCentered = corrected.map((p) => ({ x: (p.x - cx) * s, y: -(p.y - cy) * s }));
    const refined = refineContourPolygon(baseCentered, contourMode);
    const notches = computeAutoFingerNotches(refined, 11);

    // Attach any genuine interior holes belonging strictly inside this outer contour
    const rawHoleSheetPolygonsMm: Point2D[][] = [];
    const holePolygonsMm: Point2D[][] = [];
    for (const h of holeSheetPolys) {
      if (pointInPoly(h.centroidPx, simpPx)) {
        rawHoleSheetPolygonsMm.push(h.sheetPts);
        const { corrected: hCorr } = applyParallaxToPolygon(
          h.sheetPts,
          ws.pose,
          objectHeightMm * parallaxRatio,
          s
        );
        holePolygonsMm.push(hCorr.map((p) => ({ x: (p.x - cx) * s, y: -(p.y - cy) * s })));
      }
    }

    let rMinX = Infinity, rMaxX = -Infinity, rMinY = Infinity, rMaxY = -Infinity;
    for (const p of refined) {
      if (p.x < rMinX) rMinX = p.x;
      if (p.x > rMaxX) rMaxX = p.x;
      if (p.y < rMinY) rMinY = p.y;
      if (p.y > rMaxY) rMaxY = p.y;
    }

    traces.push({
      id: `tool_${Date.now()}_${idx}`,
      name: `Herramienta ${idx + 1}`,
      rawSheetPolygonMm: sheetPts,
      correctedSheetPolygonMm: corrected,
      basePolygonMm: baseCentered,
      polygonMm: refined,
      rawHoleSheetPolygonsMm: rawHoleSheetPolygonsMm.length > 0 ? rawHoleSheetPolygonsMm : undefined,
      holePolygonsMm: holePolygonsMm.length > 0 ? holePolygonsMm : undefined,
      sheetCentroidMm: { x: cx, y: cy },
      offsetX: 0,
      offsetY: 0,
      rotationDeg: 0,
      mirrorX: false,
      customDepthMm: null,
      toolLabel: '',
      contourMode,
      objectHeightMm,
      parallaxRatio,
      maxParallaxShiftMm: maxShiftMm,
      widthMm: rMaxX - rMinX,
      heightMm: rMaxY - rMinY,
      fingerNotches: notches,
      createdAt: Date.now(),
    });
  });

  traces.sort((a, b) => b.widthMm * b.heightMm - a.widthMm * a.heightMm);
  return traces;
}

/** Recompute parallax, paper scale, or contour refinement on an existing ToolTrace live. */
export function recomputeToolParallax(
  tool: ToolTrace,
  pose: CameraPose,
  objectHeightMm: number,
  parallaxRatio: number,
  paperScale = 1.0,
  contourModeOverride?: ContourSnapMode
): ToolTrace {
  const s = Math.max(0.5, Math.min(1.5, paperScale));
  const mode = contourModeOverride ?? tool.contourMode ?? 'free';
  const { corrected, maxShiftMm } = applyParallaxToPolygon(
    tool.rawSheetPolygonMm,
    pose,
    objectHeightMm * parallaxRatio,
    s
  );
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of corrected) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const baseCentered = corrected.map((p) => ({ x: (p.x - cx) * s, y: -(p.y - cy) * s }));
  const refined = refineContourPolygon(baseCentered, mode);
  const holePolygonsMm =
    tool.rawHoleSheetPolygonsMm && tool.rawHoleSheetPolygonsMm.length > 0
      ? tool.rawHoleSheetPolygonsMm.map((hPts) => {
          const { corrected: hCorr } = applyParallaxToPolygon(hPts, pose, objectHeightMm * parallaxRatio, s);
          return hCorr.map((p) => ({ x: (p.x - cx) * s, y: -(p.y - cy) * s }));
        })
      : tool.holePolygonsMm;
  let rMinX = Infinity, rMaxX = -Infinity, rMinY = Infinity, rMaxY = -Infinity;
  for (const p of refined) {
    if (p.x < rMinX) rMinX = p.x;
    if (p.x > rMaxX) rMaxX = p.x;
    if (p.y < rMinY) rMinY = p.y;
    if (p.y > rMaxY) rMaxY = p.y;
  }
  return {
    ...tool,
    correctedSheetPolygonMm: corrected,
    basePolygonMm: baseCentered,
    polygonMm: refined,
    holePolygonsMm,
    sheetCentroidMm: { x: cx, y: cy },
    contourMode: mode,
    objectHeightMm,
    parallaxRatio,
    maxParallaxShiftMm: maxShiftMm,
    widthMm: rMaxX - rMinX,
    heightMm: rMaxY - rMinY,
    fingerNotches: computeAutoFingerNotches(refined, 11),
  };
}
