import Module from 'manifold-3d';
import manifoldWasmUrl from 'manifold-3d/manifold.wasm?url';
import { zipSync, strToU8 } from 'fflate';
import { BinConfig, BuiltCadResult, MeshGeometryData, Point2D, ToolTrace } from './types';

const GF_PITCH = 42.0;
const GF_TOL = 0.25;
const GF_OUTER_R = 3.75;
const GF_BASE_H = 4.75;
const GF_UNIT_H = 7.0;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let wasmPromise: Promise<any> | null = null;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
async function getManifold(): Promise<any> {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const m = await Module({ locateFile: () => manifoldWasmUrl });
      m.setup();
      return m;
    })();
  }
  return wasmPromise;
}

function rotatePoint(p: Point2D, deg: number): Point2D {
  if (!deg) return p;
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  return { x: p.x * c - p.y * s, y: p.x * s + p.y * c };
}

function ensureCCW(pts: [number, number][]): [number, number][] {
  let area2 = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    area2 += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
  }
  return area2 < 0 ? [...pts].reverse() : pts;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function roundedRectCS(CrossSection: any, w: number, h: number, r: number, segs = 20) {
  const rr = Math.min(r, w / 2 - 0.05, h / 2 - 0.05);
  return CrossSection.square([w - 2 * rr, h - 2 * rr], true).offset(rr, 'Round', 2, segs);
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function buildGridfinityFoot(Manifold: any, CrossSection: any, magnets: boolean, screws: boolean) {
  const cBot = roundedRectCS(CrossSection, 35.6, 35.6, 0.8, 14);
  const cMid = roundedRectCS(CrossSection, 37.2, 37.2, 1.6, 14);
  const cTop = roundedRectCS(CrossSection, 41.5, 41.5, 3.75, 18);

  const s0 = Manifold.extrude(cBot, 0.01);
  const s1 = Manifold.extrude(cMid, 0.01).translate([0, 0, 0.8]);
  const s2 = Manifold.extrude(cMid, 1.8).translate([0, 0, 0.8]);
  const s3 = Manifold.extrude(cMid, 0.01).translate([0, 0, 2.6]);
  const s4 = Manifold.extrude(cTop, 0.01).translate([0, 0, GF_BASE_H]);

  let foot = Manifold.union([Manifold.hull([s0, s1]), s2, Manifold.hull([s3, s4])]);

  if (magnets || screws) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const holes: any[] = [];
    for (const sx of [-13, 13]) {
      for (const sy of [-13, 13]) {
        if (magnets) holes.push(Manifold.cylinder(2.4, 3.1, 3.1, 20).translate([sx, sy, -0.1]));
        if (screws) holes.push(Manifold.cylinder(4.6, 1.6, 1.6, 16).translate([sx, sy, -0.1]));
      }
    }
    foot = foot.subtract(Manifold.union(holes));
  }
  return foot;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function buildStackingLip(Manifold: any, CrossSection: any, w: number, h: number, zBase: number) {
  const outer = Manifold.extrude(roundedRectCS(CrossSection, w, h, GF_OUTER_R, 20), 4.4).translate([0, 0, zBase - 0.1]);
  const inBot = Manifold.extrude(roundedRectCS(CrossSection, w - 5.2, h - 5.2, 1.15, 16), 0.01).translate([0, 0, zBase - 0.2]);
  const inMid = Manifold.extrude(roundedRectCS(CrossSection, w - 5.2, h - 5.2, 1.15, 16), 1.8).translate([0, 0, zBase]);
  const inMidTop = Manifold.extrude(roundedRectCS(CrossSection, w - 5.2, h - 5.2, 1.15, 16), 0.01).translate([0, 0, zBase + 1.8]);
  const inTop = Manifold.extrude(roundedRectCS(CrossSection, w - 1.4, h - 1.4, 3.05, 16), 0.1).translate([0, 0, zBase + 4.4]);
  const cut = Manifold.union([Manifold.hull([inBot, inMid]), Manifold.hull([inMidTop, inTop])]);
  return outer.subtract(cut);
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function extractMeshData(man: any): MeshGeometryData {
  const mesh = man.getMesh();
  const numVert = mesh.numVert;
  const numProp = mesh.numProp;
  const positions = new Float32Array(numVert * 3);
  for (let i = 0; i < numVert; i++) {
    positions[i * 3] = mesh.vertProperties[i * numProp];
    positions[i * 3 + 1] = mesh.vertProperties[i * numProp + 1];
    positions[i * 3 + 2] = mesh.vertProperties[i * numProp + 2];
  }
  const indices = new Uint32Array(mesh.triVerts);
  return { positions, indices };
}

/**
 * Split a Manifold along X=0 with an interlocking dovetail joint (0.25 mm print clearance)
 * when a bin exceeds the user's selected printer bed size!
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function splitWithDovetailX(Manifold: any, CrossSection: any, solid: any, totalH: number, spanY: number) {
  const big = 600;
  // Build interlocking dovetail teeth along X=0
  const teethPos: [number, number][][] = [];
  const count = Math.max(1, Math.min(3, Math.floor(spanY / 50)));
  for (let i = 0; i < count; i++) {
    const cy = (i - (count - 1) / 2) * (spanY / (count + 0.5));
    teethPos.push([
      [-0.5, cy - 4.0],
      [7.0, cy - 6.2],
      [7.0, cy + 6.2],
      [-0.5, cy + 4.0],
    ]);
  }
  const leftHalfBase = CrossSection.square([big, big], false).translate([-big, -big / 2]);
  const teethCS = new CrossSection(teethPos, 'Positive');
  const leftMask2D = leftHalfBase.add(teethCS);
  const leftMask = Manifold.extrude(leftMask2D, totalH + 20).translate([0, 0, -5]);

  // Right mask gets 0.25 mm clearance gap on dovetail
  const rightCut2D = leftHalfBase.add(teethCS.offset(0.25, 'Miter', 2, 8));
  const rightCut = Manifold.extrude(rightCut2D, totalH + 20).translate([0, 0, -5]);

  const partLeft = solid.intersect(leftMask);
  const partRight = solid.subtract(rightCut);
  return [partLeft, partRight];
}

/**
 * Rasterize any text/numbers (including Spanish accents, Ø, mm, etc.) onto an offscreen canvas
 * and convert horizontal pixel runs into a guaranteed watertight Clipper2 CrossSection in exact mm!
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function buildTextCrossSection(CrossSection: any, text: string, heightMm: number, maxWidthMm: number): { cs: any; widthMm: number; heightMm: number } | null {
  const clean = text.trim();
  if (!clean) return null;

  const pxPerMm = 7; // crisp ~0.14 mm resolution (< half a 0.4 mm nozzle!)
  const fontPx = Math.max(24, Math.round(heightMm * pxPerMm * 1.15));
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const fontSpec = `800 ${fontPx}px "Inter", "DejaVu Sans", "Arial", sans-serif`;
  ctx.font = fontSpec;
  const measured = ctx.measureText(clean);
  const rawW = Math.ceil(measured.width) + 16;
  const rawH = Math.ceil(fontPx * 1.35) + 12;
  canvas.width = Math.max(16, rawW);
  canvas.height = Math.max(16, rawH);

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = fontSpec;
  ctx.fillStyle = '#ffffff';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillText(clean, canvas.width / 2, canvas.height / 2);

  const img = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  let minX = canvas.width, maxX = -1, minY = canvas.height, maxY = -1;
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      if (img[(y * canvas.width + x) * 4 + 3] > 110) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) return null;

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  // Scale to exact target heightMm, shrinking proportionally if longer than maxWidthMm
  let mmPerPx = heightMm / cropH;
  if (cropW * mmPerPx > maxWidthMm) {
    mmPerPx = maxWidthMm / cropW;
  }
  const actualW = cropW * mmPerPx;
  const actualH = cropH * mmPerPx;

  // Build run-length rectangles per row with tiny overlap so adjacent rows fuse seamlessly
  const rects: [number, number][][] = [];
  const eps = mmPerPx * 0.08;
  for (let y = minY; y <= maxY; y++) {
    let runStart = -1;
    // Flip Y so canvas top maps to +Y in CAD coordinates
    const yTop = actualH / 2 - (y - minY) * mmPerPx + eps;
    const yBot = actualH / 2 - (y - minY + 1) * mmPerPx - eps;
    for (let x = minX; x <= maxX + 1; x++) {
      const on = x <= maxX && img[(y * canvas.width + x) * 4 + 3] > 110;
      if (on && runStart < 0) {
        runStart = x;
      } else if (!on && runStart >= 0) {
        const x0 = (runStart - minX) * mmPerPx - actualW / 2 - eps;
        const x1 = (x - minX) * mmPerPx - actualW / 2 + eps;
        rects.push([
          [x0, yBot],
          [x1, yBot],
          [x1, yTop],
          [x0, yTop],
        ]);
        runStart = -1;
      }
    }
  }
  if (rects.length === 0) return null;
  const cs = new CrossSection(rects, 'Positive');
  return { cs, widthMm: actualW, heightMm: actualH };
}

/**
 * Build full 3D watertight GridSnap model in browser WASM!
 */
export async function buildCadInBrowser(tools: ToolTrace[], cfg: BinConfig): Promise<BuiltCadResult> {
  if (tools.length === 0) throw new Error('Añade al menos una herramienta para generar el modelo 3D.');
  const wasm = await getManifold();
  const { Manifold, CrossSection } = wasm;

  // Assemble combined 2D cavity CrossSection from all placed tools + clearance + finger notches
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cavityParts: any[] = [];
  for (const t of tools) {
    const pts: [number, number][] = ensureCCW(
      t.polygonMm.map((p) => {
        const rp = rotatePoint(p, t.rotationDeg);
        return [rp.x + t.offsetX, rp.y + t.offsetY];
      })
    );
    let cs = new CrossSection([pts], 'Positive');
    if (cfg.clearanceMm !== 0) {
      cs = cs.offset(cfg.clearanceMm, 'Round', 2, 14);
    }
    cavityParts.push(cs);

    if (cfg.fingerNotches) {
      for (const n of t.fingerNotches) {
        const rn = rotatePoint({ x: n.x, y: n.y }, t.rotationDeg);
        cavityParts.push(CrossSection.circle(n.radius, 20).translate([rn.x + t.offsetX, rn.y + t.offsetY]));
      }
    }
  }

  let cavity2D = cavityParts[0];
  for (let i = 1; i < cavityParts.length; i++) cavity2D = cavity2D.add(cavityParts[i]);

  const cb = cavity2D.bounds(); // { min: [x,y], max: [x,y] }
  const cavW = cb.max[0] - cb.min[0];
  const cavH = cb.max[1] - cb.min[1];
  const cavCx = (cb.min[0] + cb.max[0]) / 2;
  const cavCy = (cb.min[1] + cb.max[1]) / 2;
  const hasLabel = cfg.mode !== 'fit_test_ring' && cfg.labelText.trim().length > 0;
  const labelBandMm = hasLabel ? cfg.labelSizeMm + 4.5 : 0;
  // Center cavity in X, and shift slightly +Y (back) when a front label band is active so label never overlaps tool!
  cavity2D = cavity2D.translate([-cavCx, -cavCy + labelBandMm / 2]);

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let mainSolids: any[] = [];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let inlaySolids: any[] = [];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let labelSolids: any[] = [];
  let gridUnits: [number, number, number] | undefined;

  if (cfg.mode === 'fit_test_ring') {
    const outer = cavity2D.offset(4.5, 'Round', 2, 16);
    const ring = Manifold.extrude(outer.subtract(cavity2D), 2.6);
    mainSolids = [ring];
  } else if (cfg.mode === 'flat_tray') {
    const outerW = cavW + 2 * cfg.trayMarginMm;
    const outerH = cavH + labelBandMm + 2 * cfg.trayMarginMm;
    const totalZ = Math.max(cfg.trayHeightMm, cfg.cavityDepthMm + cfg.floorMinMm);
    const body = Manifold.extrude(roundedRectCS(CrossSection, outerW, outerH, 4.0, 20), totalZ);
    const cavZ0 = totalZ - cfg.cavityDepthMm;
    let solid = body.subtract(Manifold.extrude(cavity2D, cfg.cavityDepthMm + 1.5).translate([0, 0, cavZ0]));

    const willSplit = cfg.autoSplit && outerW > cfg.printerBedMm - 4;
    if (cfg.shadowboardInlay && !willSplit) {
      const inZ = cavZ0 - cfg.inlayThicknessMm;
      solid = solid.subtract(Manifold.extrude(cavity2D, cfg.inlayThicknessMm + 0.1).translate([0, 0, inZ]));
      inlaySolids.push(
        Manifold.extrude(cavity2D.offset(-0.08, 'Round', 2, 10), cfg.inlayThicknessMm).translate([0, 0, inZ])
      );
    }

    if (hasLabel) {
      const txt = buildTextCrossSection(CrossSection, cfg.labelText, cfg.labelSizeMm, outerW - 14);
      if (txt) {
        const labelY = -outerH / 2 + cfg.trayMarginMm + labelBandMm / 2 - 1.2;
        const tCS = txt.cs.translate([0, labelY]);
        const tH = 0.6;
        const multiLabel = cfg.labelMulticolor && !willSplit;
        if (multiLabel && cfg.labelStyle === 'raised') {
          labelSolids.push(Manifold.extrude(tCS, tH).translate([0, 0, totalZ]));
        } else if (multiLabel) {
          // Flush 2nd/3rd-color inlay embedded in top front rim!
          solid = solid.subtract(Manifold.extrude(tCS, tH + 0.1).translate([0, 0, totalZ - tH]));
          labelSolids.push(Manifold.extrude(tCS, tH).translate([0, 0, totalZ - tH]));
        } else if (cfg.labelStyle === 'raised') {
          solid = solid.add(Manifold.extrude(tCS, tH).translate([0, 0, totalZ - 0.05]));
        } else {
          solid = solid.subtract(Manifold.extrude(tCS, tH + 0.1).translate([0, 0, totalZ - tH]));
        }
      }
    }

    if (willSplit) {
      mainSolids = splitWithDovetailX(Manifold, CrossSection, solid, totalZ, outerH);
      inlaySolids = [];
      labelSolids = [];
    } else {
      mainSolids = [solid];
    }
  } else {
    // Official Gridfinity mode
    const wallMin = 3.6;
    const reqH = cavH + labelBandMm;
    const gx = cfg.autoGrid ? Math.max(1, Math.ceil((cavW + 2 * wallMin + 2 * GF_TOL) / GF_PITCH)) : Math.max(1, cfg.gridX);
    const gy = cfg.autoGrid ? Math.max(1, Math.ceil((reqH + 2 * wallMin + 2 * GF_TOL) / GF_PITCH)) : Math.max(1, cfg.gridY);

    const outerW = gx * GF_PITCH - 2 * GF_TOL;
    const outerH = gy * GF_PITCH - 2 * GF_TOL;
    const minBodyZ = GF_BASE_H + cfg.floorMinMm + cfg.cavityDepthMm + (cfg.shadowboardInlay ? cfg.inlayThicknessMm : 0);
    const hu = Math.max(cfg.heightUnits, Math.ceil(minBodyZ / GF_UNIT_H));
    const bodyTopZ = hu * GF_UNIT_H;
    gridUnits = [gx, gy, hu];

    const singleFoot = buildGridfinityFoot(Manifold, CrossSection, cfg.magnets, cfg.screws);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const feetList: any[] = [];
    for (let ix = 0; ix < gx; ix++) {
      for (let iy = 0; iy < gy; iy++) {
        feetList.push(singleFoot.translate([(ix - (gx - 1) / 2) * GF_PITCH, (iy - (gy - 1) / 2) * GF_PITCH, 0]));
      }
    }
    const upper = Manifold.extrude(roundedRectCS(CrossSection, outerW, outerH, GF_OUTER_R, 20), bodyTopZ - GF_BASE_H + 0.05).translate([0, 0, GF_BASE_H - 0.05]);
    let solid = Manifold.union([...feetList, upper]);
    if (cfg.stackingLip) {
      solid = solid.add(buildStackingLip(Manifold, CrossSection, outerW, outerH, bodyTopZ));
    }

    const cavZ0 = bodyTopZ - cfg.cavityDepthMm;
    const cavH3D = cfg.cavityDepthMm + (cfg.stackingLip ? 6.0 : 1.5);
    solid = solid.subtract(Manifold.extrude(cavity2D, cavH3D).translate([0, 0, cavZ0]));

    const willSplit = cfg.autoSplit && outerW > cfg.printerBedMm - 4;
    if (cfg.shadowboardInlay && !willSplit) {
      const inZ = cavZ0 - cfg.inlayThicknessMm;
      solid = solid.subtract(Manifold.extrude(cavity2D, cfg.inlayThicknessMm + 0.1).translate([0, 0, inZ]));
      inlaySolids.push(
        Manifold.extrude(cavity2D.offset(-0.08, 'Round', 2, 10), cfg.inlayThicknessMm).translate([0, 0, inZ])
      );
    }

    if (hasLabel) {
      const lipMargin = cfg.stackingLip ? 4.2 : 2.5;
      const txt = buildTextCrossSection(CrossSection, cfg.labelText, cfg.labelSizeMm, outerW - 2 * lipMargin - 6);
      if (txt) {
        // Place cleanly on front top deck, well inside the stacking lip and well clear of the shifted cavity!
        const labelY = -outerH / 2 + lipMargin + txt.heightMm / 2 + 1.4;
        const tCS = txt.cs.translate([0, labelY]);
        const tH = 0.6;
        const multiLabel = cfg.labelMulticolor && !willSplit;
        if (multiLabel && cfg.labelStyle === 'raised') {
          labelSolids.push(Manifold.extrude(tCS, tH).translate([0, 0, bodyTopZ]));
        } else if (multiLabel) {
          // Flush 2nd/3rd-color inlay embedded in top front deck (3 crisp layers!)
          solid = solid.subtract(Manifold.extrude(tCS, tH + 0.1).translate([0, 0, bodyTopZ - tH]));
          labelSolids.push(Manifold.extrude(tCS, tH).translate([0, 0, bodyTopZ - tH]));
        } else if (cfg.labelStyle === 'raised') {
          solid = solid.add(Manifold.extrude(tCS, tH).translate([0, 0, bodyTopZ - 0.05]));
        } else {
          solid = solid.subtract(Manifold.extrude(tCS, tH + 0.1).translate([0, 0, bodyTopZ - tH]));
        }
      }
    }

    if (willSplit) {
      mainSolids = splitWithDovetailX(Manifold, CrossSection, solid, bodyTopZ + 5, outerH);
      inlaySolids = [];
      labelSolids = [];
    } else {
      mainSolids = [solid];
    }
  }

  // Extract geometry buffers & stats
  let totalVolMm3 = 0;
  let totalTris = 0;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;

  const mainParts = mainSolids.map((s) => {
    totalVolMm3 += s.volume();
    const bb = s.boundingBox();
    minX = Math.min(minX, bb.min[0]); maxX = Math.max(maxX, bb.max[0]);
    minY = Math.min(minY, bb.min[1]); maxY = Math.max(maxY, bb.max[1]);
    minZ = Math.min(minZ, bb.min[2]); maxZ = Math.max(maxZ, bb.max[2]);
    const g = extractMeshData(s);
    totalTris += g.indices.length / 3;
    return g;
  });

  const inlayParts = inlaySolids.map((s) => {
    totalVolMm3 += s.volume();
    const g = extractMeshData(s);
    totalTris += g.indices.length / 3;
    return g;
  });

  const labelParts = labelSolids.map((s) => {
    totalVolMm3 += s.volume();
    const g = extractMeshData(s);
    totalTris += g.indices.length / 3;
    return g;
  });

  const extX = maxX - minX;
  const extY = maxY - minY;
  const extZ = maxZ - minZ;
  const volCm3 = totalVolMm3 / 1000;
  // Realistic 15% gyroid + 2-3 walls effective density factor (~0.30 for bins, ~0.65 for thin ring)
  const fillFactor = cfg.mode === 'fit_test_ring' ? 0.65 : 0.3;
  const estGrams = Math.max(0.8, volCm3 * 1.24 * fillFactor);
  const estMinutes = Math.max(3, Math.round(estGrams * 1.55));
  const fitsBed = (mainParts.length > 1 ? extX / 2 + 8 : extX) <= cfg.printerBedMm - 4 && extY <= cfg.printerBedMm - 4;

  return {
    mainParts,
    inlayParts,
    labelParts,
    stats: {
      mode: cfg.mode,
      gridUnits,
      extentsMm: [Number(extX.toFixed(1)), Number(extY.toFixed(1)), Number(extZ.toFixed(1))],
      volumeCm3: Number(volCm3.toFixed(1)),
      estGramsPla: Number(estGrams.toFixed(1)),
      estMinutes,
      fitsBed,
      splitPartsCount: mainParts.length,
      triangleCount: Math.round(totalTris),
    },
  };
}

/** Export binary STL buffer from one or more MeshGeometryData parts. */
export function buildBinaryStlBlob(parts: MeshGeometryData[]): Blob {
  const totalTris = parts.reduce((acc, p) => acc + p.indices.length / 3, 0);
  const buf = new ArrayBuffer(84 + totalTris * 50);
  const view = new DataView(buf);
  const header = 'GridSnap Open Source Watertight STL';
  for (let i = 0; i < header.length; i++) view.setUint8(i, header.charCodeAt(i));
  view.setUint32(80, totalTris, true);

  let off = 84;
  for (const part of parts) {
    const { positions: v, indices: idx } = part;
    for (let i = 0; i < idx.length; i += 3) {
      const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
      const ax = v[a], ay = v[a + 1], az = v[a + 2];
      const bx = v[b], by = v[b + 1], bz = v[b + 2];
      const cx = v[c], cy = v[c + 1], cz = v[c + 2];
      const ux = bx - ax, uy = by - ay, uz = bz - az;
      const vx = cx - ax, vy = cy - ay, vz = cz - az;
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      view.setFloat32(off, nx, true); view.setFloat32(off + 4, ny, true); view.setFloat32(off + 8, nz, true);
      view.setFloat32(off + 12, ax, true); view.setFloat32(off + 16, ay, true); view.setFloat32(off + 20, az, true);
      view.setFloat32(off + 24, bx, true); view.setFloat32(off + 28, by, true); view.setFloat32(off + 32, bz, true);
      view.setFloat32(off + 36, cx, true); view.setFloat32(off + 40, cy, true); view.setFloat32(off + 44, cz, true);
      view.setUint16(off + 48, 0, true);
      off += 50;
    }
  }
  return new Blob([buf], { type: 'application/octet-stream' });
}

/**
 * Export OrcaSlicer / Bambu Studio compatible Multi-Color 3MF archive directly in the browser!
 * Packages body + contrast floor + text label as <components> inside ONE assembly <object>
 * so slicers preserve exact Z-heights (never dropping elevated inlays/letters to Z=0).
 */
export function buildMulticolor3mfBlob(
  cad: BuiltCadResult,
  title = 'GridSnap_Bin',
  labelUsesThirdExtruder = false
): Blob {
  const objectsXml: string[] = [];
  const itemsXml: string[] = [];
  const msXml: string[] = [];
  let oid = 1;

  const pushMeshObject = (mesh: MeshGeometryData, name: string): number => {
    const id = oid++;
    const vLines: string[] = [];
    for (let i = 0; i < mesh.positions.length; i += 3) {
      vLines.push(`     <vertex x="${mesh.positions[i].toFixed(4)}" y="${mesh.positions[i + 1].toFixed(4)}" z="${mesh.positions[i + 2].toFixed(4)}"/>`);
    }
    const tLines: string[] = [];
    for (let i = 0; i < mesh.indices.length; i += 3) {
      tLines.push(`     <triangle v1="${mesh.indices[i]}" v2="${mesh.indices[i + 1]}" v3="${mesh.indices[i + 2]}"/>`);
    }
    objectsXml.push(`  <object id="${id}" name="${name}" type="model">
   <mesh>
    <vertices>
${vLines.join('\n')}
    </vertices>
    <triangles>
${tLines.join('\n')}
    </triangles>
   </mesh>
  </object>`);
    return id;
  };

  const hasSubParts = cad.inlayParts.length > 0 || cad.labelParts.length > 0;
  if (cad.mainParts.length === 1 && hasSubParts) {
    // Single rigid multi-part assembly so Z coordinates stay locked in OrcaSlicer & Bambu Studio
    const compEntries: { id: number; name: string; extruder: number }[] = [];
    const bodyId = pushMeshObject(cad.mainParts[0], `${title}_Cuerpo`);
    compEntries.push({ id: bodyId, name: `${title}_Cuerpo`, extruder: 1 });

    cad.inlayParts.forEach((m, i) => {
      const name = cad.inlayParts.length > 1 ? `${title}_Fondo_${i + 1}` : `${title}_Fondo_Contraste`;
      compEntries.push({ id: pushMeshObject(m, name), name, extruder: 2 });
    });

    const labelExtruder = cad.inlayParts.length > 0 && labelUsesThirdExtruder ? 3 : 2;
    cad.labelParts.forEach((m, i) => {
      const name = cad.labelParts.length > 1 ? `${title}_Etiqueta_${i + 1}` : `${title}_Etiqueta_Texto`;
      compEntries.push({ id: pushMeshObject(m, name), name, extruder: labelExtruder });
    });

    const assemblyId = oid++;
    const compLines = compEntries
      .map((c) => `    <component objectid="${c.id}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>`)
      .join('\n');
    objectsXml.push(`  <object id="${assemblyId}" name="${title}" type="model">
   <components>
${compLines}
   </components>
  </object>`);
    itemsXml.push(`  <item objectid="${assemblyId}" transform="1 0 0 0 1 0 0 0 1 110.00 110.00 0" printable="1"/>`);

    const partLines = compEntries
      .map(
        (c) => `    <part id="${c.id}" subtype="normal_part">
      <metadata key="name" value="${c.name}"/>
      <metadata key="extruder" value="${c.extruder}"/>
    </part>`
      )
      .join('\n');
    msXml.push(`  <object id="${assemblyId}">
    <metadata key="name" value="${title}"/>
    <metadata key="extruder" value="1"/>
${partLines}
  </object>`);
  } else {
    // Single-color or dovetail-split plate items
    cad.mainParts.forEach((m, i) => {
      const shiftX = cad.mainParts.length > 1 ? (i === 0 ? -10 : 10) : 0;
      const name = cad.mainParts.length > 1 ? `${title}_Parte_${i + 1}` : `${title}_Cuerpo`;
      const id = pushMeshObject(m, name);
      itemsXml.push(`  <item objectid="${id}" transform="1 0 0 0 1 0 0 0 1 ${(110 + shiftX).toFixed(2)} 110.00 0" printable="1"/>`);
      msXml.push(`  <object id="${id}">
    <metadata key="name" value="${name}"/>
    <metadata key="extruder" value="1"/>
  </object>`);
    });
  }

  const modelXml = `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
 <metadata name="Application">GridSnap-1.0</metadata>
 <metadata name="Title">${title}</metadata>
 <resources>
${objectsXml.join('\n')}
 </resources>
 <build>
${itemsXml.join('\n')}
 </build>
</model>`;

  const contentTypes = `<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>`;

  const rels = `<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>`;

  const modelSettings = `<?xml version="1.0" encoding="UTF-8"?>
<config>
${msXml.join('\n')}
</config>`;

  const zipped = zipSync({
    '[Content_Types].xml': strToU8(contentTypes),
    '_rels/.rels': strToU8(rels),
    '3D/3dmodel.model': strToU8(modelXml),
    'Metadata/model_settings.config': strToU8(modelSettings),
  });
  return new Blob([new Uint8Array(zipped)], { type: 'application/vnd.ms-package.3dmanufacturing-3dmodel+xml' });
}

/** Export exact 1:1 millimeter SVG for Cricut, Laser Cutter & EVA Foam Shadowboards! */
export function buildSvg1to1Blob(tools: ToolTrace[], marginMm = 12): Blob {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const polys = tools.map((t) =>
    t.polygonMm.map((p) => {
      const rp = rotatePoint(p, t.rotationDeg);
      const x = rp.x + t.offsetX;
      const y = -(rp.y + t.offsetY);
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      return { x, y };
    })
  );
  const w = maxX - minX + 2 * marginMm;
  const h = maxY - minY + 2 * marginMm;
  const ox = -minX + marginMm;
  const oy = -minY + marginMm;

  const paths = polys.map(
    (pts) => `  <path d="M ${pts.map((p) => `${(p.x + ox).toFixed(3)},${(p.y + oy).toFixed(3)}`).join(' L ')} Z" fill="none" stroke="#000000" stroke-width="0.2"/>`
  );
  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${w.toFixed(3)}mm" height="${h.toFixed(3)}mm" viewBox="0 0 ${w.toFixed(3)} ${h.toFixed(3)}">
  <!-- GridSnap 1:1 exact millimeter cutout for Cricut / Laser / EVA Foam -->
  <rect x="0.1" y="0.1" width="${(w - 0.2).toFixed(3)}" height="${(h - 0.2).toFixed(3)}" rx="4" fill="none" stroke="#0284c7" stroke-width="0.2"/>
${paths.join('\n')}
</svg>`;
  return new Blob([svg], { type: 'image/svg+xml' });
}
