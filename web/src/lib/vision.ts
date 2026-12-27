import { CameraPose, FingerNotch, PaperType, Point2D, SHEETS, ToolTrace } from './types';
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

/** Compute automatic PCA opposing finger scoops around centroid perpendicular to major axis. */
export function computeAutoFingerNotches(polyCenteredMm: Point2D[], radiusMm = 11): FingerNotch[] {
  if (polyCenteredMm.length < 3) return [];
  let cx = 0, cy = 0;
  for (const p of polyCenteredMm) { cx += p.x; cy += p.y; }
  cx /= polyCenteredMm.length;
  cy /= polyCenteredMm.length;

  let cxx = 0, cxy = 0, cyy = 0;
  for (const p of polyCenteredMm) {
    const dx = p.x - cx, dy = p.y - cy;
    cxx += dx * dx; cxy += dx * dy; cyy += dy * dy;
  }
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const majX = Math.cos(theta), majY = Math.sin(theta);
  const minX = -majY, minY = majX;

  let minMaj = Infinity, maxMaj = -Infinity;
  for (const p of polyCenteredMm) {
    const pm = (p.x - cx) * majX + (p.y - cy) * majY;
    if (pm < minMaj) minMaj = pm;
    if (pm > maxMaj) maxMaj = pm;
  }
  const majSpan = Math.max(maxMaj - minMaj, 1);
  const band = Math.max(8, 0.2 * majSpan);
  let lo = Infinity, hi = -Infinity;
  for (const p of polyCenteredMm) {
    const pm = (p.x - cx) * majX + (p.y - cy) * majY;
    if (Math.abs(pm) <= band) {
      const pn = (p.x - cx) * minX + (p.y - cy) * minY;
      if (pn < lo) lo = pn;
      if (pn > hi) hi = pn;
    }
  }
  if (!isFinite(lo) || !isFinite(hi)) { lo = -12; hi = 12; }
  const out = radiusMm * 0.45;
  return [
    { x: cx + minX * (hi + out), y: cy + minY * (hi + out), radius: radiusMm },
    { x: cx + minX * (lo - out), y: cy + minY * (lo - out), radius: radiusMm },
  ];
}

export interface RectifiedWorkspace {
  pose: CameraPose;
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

/** Fast sRGB -> approximate CIE LAB luminance & chroma for shadow suppression. */
function rgbToLabApprox(r: number, g: number, b: number): [number, number, number] {
  const L = 0.299 * r + 0.587 * g + 0.114 * b;
  const A = (r - g) * 0.7 + 128;
  const B = ((r + g) * 0.5 - b) * 0.7 + 128;
  return [L, A, B];
}

function buildScoreMap(roi: ImageData, pxPerMm: number): { scoreMap: Uint8Array; defaultThreshold: number } {
  const { width: W, height: H, data } = roi;
  const border = Math.max(6, Math.round(2.5 * pxPerMm));
  // Estimate background L/A/B from border pixels + linear illumination gradient on L
  let sumX = 0, sumY = 0, sumXX = 0, sumYY = 0, sumXY = 0, sumL = 0, sumXL = 0, sumYL = 0;
  let sumA = 0, sumB = 0, n = 0;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (y >= border && y < H - border && x >= border && x < W - border) continue;
      const idx = (y * W + x) * 4;
      const [L, A, B] = rgbToLabApprox(data[idx], data[idx + 1], data[idx + 2]);
      sumX += x; sumY += y; sumXX += x * x; sumYY += y * y; sumXY += x * y;
      sumL += L; sumXL += x * L; sumYL += y * L;
      sumA += A; sumB += B; n++;
    }
  }
  const bgA = sumA / Math.max(1, n);
  const bgB = sumB / Math.max(1, n);
  // Fit plane L = a*x + b*y + c via 3x3 normal equations
  const meanL = sumL / Math.max(1, n);
  const mx = sumX / Math.max(1, n);
  const my = sumY / Math.max(1, n);
  const vx = sumXX / Math.max(1, n) - mx * mx;
  const vy = sumYY / Math.max(1, n) - my * my;
  const slopeX = vx > 1 ? (sumXL / n - mx * meanL) / vx : 0;
  const slopeY = vy > 1 ? (sumYL / n - my * meanL) / vy : 0;

  const scoreMap = new Uint8Array(W * H);
  const hist = new Uint32Array(256);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      const [L, A, B] = rgbToLabApprox(data[idx], data[idx + 1], data[idx + 2]);
      const expectedL = meanL + slopeX * (x - mx) + slopeY * (y - my);
      const dL = Math.max(0, expectedL - L);
      const dAB = Math.hypot(A - bgA, B - bgB);
      // Weight chroma heavily so gray cast shadows stay low while colored/dark tools spike!
      const s = Math.min(255, Math.round(Math.max(dL * 0.9 + dAB * 2.1, dAB * 2.8) * 1.6));
      scoreMap[y * W + x] = s;
      hist[s]++;
    }
  }

  // Otsu threshold on scoreMap
  const total = W * H;
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];
  let wB = 0, sumB_o = 0, maxVar = -1, bestT = 55;
  for (let t = 28; t < 160; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB_o += t * hist[t];
    const mB = sumB_o / wB;
    const mF = (sumAll - sumB_o) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > maxVar) {
      maxVar = v;
      bestT = t;
    }
  }
  return { scoreMap, defaultThreshold: Math.max(36, Math.min(130, bestT)) };
}

export function thresholdAndCleanMask(scoreMap: Uint8Array, W: number, H: number, threshold: number): Uint8Array {
  const m = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) m[i] = scoreMap[i] >= threshold ? 1 : 0;

  // Fast separable box dilate/erode (morphological close -> open to remove noise & fill glints)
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

  let clean = morph(m, 3, true);
  clean = morph(clean, 3, false);
  clean = morph(clean, 2, false);
  clean = morph(clean, 2, true);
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
 * Calibrate & rectify an uploaded photo (auto ArUco detection, or manual 4-corner fallback!).
 */
export function calibrateAndRectifyPhoto(
  sourceCanvas: HTMLCanvasElement,
  paper: PaperType,
  manualCornersPx?: Point2D[],
  pxPerMm = 4.5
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

  const sheetCanvas = warpImageToSheet(imgData, H_sheetToImg, paper, pxPerMm);
  const padY = spec.marginMm + spec.markerSizeMm + 4;
  const padX = spec.marginMm + 3;
  const rx = Math.round(padX * pxPerMm);
  const ry = Math.round(padY * pxPerMm);
  const rw = Math.round((spec.widthMm - 2 * padX) * pxPerMm);
  const rh = Math.round((spec.heightMm - 2 * padY) * pxPerMm);

  const roiData = sheetCanvas.getContext('2d')!.getImageData(rx, ry, rw, rh);
  const { scoreMap, defaultThreshold } = buildScoreMap(roiData, pxPerMm);
  const mask = thresholdAndCleanMask(scoreMap, rw, rh, defaultThreshold);

  return {
    pose,
    sheetCanvas,
    roiData,
    roiOffsetMm: { x: padX, y: padY },
    pxPerMm,
    mask,
    scoreMap,
    defaultThreshold,
  };
}

/** Convert current binary mask into clean parallax-corrected & printer-scale-calibrated ToolTrace objects. */
export function extractToolsFromWorkspace(
  ws: RectifiedWorkspace,
  objectHeightMm: number,
  parallaxRatio: number,
  simplifyEpsMm = 0.55,
  paperScale = 1.0
): ToolTrace[] {
  const s = Math.max(0.5, Math.min(1.5, paperScale));
  const { width: W, height: H } = ws.roiData;
  const minAreaPx = Math.round(70 * ws.pxPerMm * ws.pxPerMm);
  const rawContours = extractContoursFromMask(ws.mask, W, H, minAreaPx);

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

    const centeredCorr = corrected.map((p) => ({ x: (p.x - cx) * s, y: -(p.y - cy) * s }));
    const notches = computeAutoFingerNotches(centeredCorr, 11);

    traces.push({
      id: `tool_${Date.now()}_${idx}`,
      name: `Herramienta ${idx + 1}`,
      rawSheetPolygonMm: sheetPts,
      correctedSheetPolygonMm: corrected,
      polygonMm: centeredCorr,
      sheetCentroidMm: { x: cx, y: cy },
      offsetX: 0,
      offsetY: 0,
      rotationDeg: 0,
      objectHeightMm,
      parallaxRatio,
      maxParallaxShiftMm: maxShiftMm,
      widthMm: (maxX - minX) * s,
      heightMm: (maxY - minY) * s,
      fingerNotches: notches,
      createdAt: Date.now(),
    });
  });

  traces.sort((a, b) => b.widthMm * b.heightMm - a.widthMm * a.heightMm);
  return traces;
}

/** Recompute parallax & paper scale calibration on an existing ToolTrace live. */
export function recomputeToolParallax(
  tool: ToolTrace,
  pose: CameraPose,
  objectHeightMm: number,
  parallaxRatio: number,
  paperScale = 1.0
): ToolTrace {
  const s = Math.max(0.5, Math.min(1.5, paperScale));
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
  const centeredCorr = corrected.map((p) => ({ x: (p.x - cx) * s, y: -(p.y - cy) * s }));
  return {
    ...tool,
    correctedSheetPolygonMm: corrected,
    polygonMm: centeredCorr,
    sheetCentroidMm: { x: cx, y: cy },
    objectHeightMm,
    parallaxRatio,
    maxParallaxShiftMm: maxShiftMm,
    widthMm: (maxX - minX) * s,
    heightMm: (maxY - minY) * s,
    fingerNotches: computeAutoFingerNotches(centeredCorr, 11),
  };
}
