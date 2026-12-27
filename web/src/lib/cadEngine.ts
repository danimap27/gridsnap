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

function transformPoint(p: Point2D, deg: number, mirrorX?: boolean): Point2D {
  const px = mirrorX ? -p.x : p.x;
  if (!deg) return { x: px, y: p.y };
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  return { x: px * c - p.y * s, y: px * s + p.y * c };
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

/**
 * Concave-safe 45° top entry chamfer cut for any arbitrary cavity polygon!
 * Uses finely stepped 0.25 mm offset slices that match FDM 0.2 mm print layers cleanly.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function buildTopChamferCut(Manifold: any, cs2D: any, topZ: number, chamferMm: number, extraAbove = 1.5) {
  if (chamferMm < 0.2) return null;
  const steps = Math.max(3, Math.min(8, Math.round(chamferMm / 0.25)));
  const dz = chamferMm / steps;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const slabs: any[] = [];
  for (let i = 0; i < steps; i++) {
    const off = ((i + 1) / steps) * chamferMm;
    const z0 = topZ - chamferMm + i * dz;
    const h = i === steps - 1 ? dz + extraAbove : dz + 0.05;
    slabs.push(Manifold.extrude(cs2D.offset(off, 'Round', 2, 10), h).translate([0, 0, z0]));
  }
  return Manifold.union(slabs);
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
  if (!clean || maxWidthMm < 4) return null;

  const pxPerMm = 7;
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
  let mmPerPx = heightMm / cropH;
  if (cropW * mmPerPx > maxWidthMm) {
    mmPerPx = maxWidthMm / cropW;
  }
  const actualW = cropW * mmPerPx;
  const actualH = cropH * mmPerPx;

  const rects: [number, number][][] = [];
  const eps = mmPerPx * 0.08;
  for (let y = minY; y <= maxY; y++) {
    let runStart = -1;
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

  // Build individual tool CrossSections (so each tool can have its OWN depth & inside-cavity label!)
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  interface ToolEntry { cs: any; bodyOnlyCs: any; depthMm: number; label: string; }
  const toolEntries: ToolEntry[] = [];

  for (const t of tools) {
    const pts: [number, number][] = ensureCCW(
      t.polygonMm.map((p) => {
        const rp = transformPoint(p, t.rotationDeg, t.mirrorX);
        return [rp.x + t.offsetX, rp.y + t.offsetY];
      })
    );
    let bodyCs = new CrossSection([pts], 'Positive');
    if (cfg.clearanceMm !== 0) {
      bodyCs = bodyCs.offset(cfg.clearanceMm, 'Round', 2, 14);
    }
    let fullCs = bodyCs;
    if (cfg.fingerNotches) {
      for (const n of t.fingerNotches) {
        const rn = transformPoint({ x: n.x, y: n.y }, t.rotationDeg, t.mirrorX);
        fullCs = fullCs.add(CrossSection.circle(n.radius, 20).translate([rn.x + t.offsetX, rn.y + t.offsetY]));
      }
    }
    if (cfg.keepIslands && t.holePolygonsMm && t.holePolygonsMm.length > 0) {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      let islandCs: any = null;
      const shrink = Math.max(0.4, cfg.clearanceMm + 0.25);
      for (const hPoly of t.holePolygonsMm) {
        if (hPoly.length < 3) continue;
        const hPts: [number, number][] = ensureCCW(
          hPoly.map((p) => {
            const rp = transformPoint(p, t.rotationDeg, t.mirrorX);
            return [rp.x + t.offsetX, rp.y + t.offsetY];
          })
        );
        let hCs = new CrossSection([hPts], 'Positive');
        hCs = hCs.offset(-shrink, 'Round', 2, 12);
        if (hCs.area() >= 22) {
          islandCs = islandCs ? islandCs.add(hCs) : hCs;
        }
      }
      if (islandCs) {
        // Leave solid central pillar(s) inside scissor rings / tape rolls & keep shadowboard floor non-overlapping!
        fullCs = fullCs.subtract(islandCs);
        bodyCs = bodyCs.subtract(islandCs);
      }
    }
    const depthMm = Math.max(3, t.customDepthMm ?? cfg.cavityDepthMm);
    toolEntries.push({
      cs: fullCs,
      bodyOnlyCs: bodyCs,
      depthMm,
      label: (t.toolLabel || '').trim(),
    });
  }

  let unionCavity2D = toolEntries[0].cs;
  for (let i = 1; i < toolEntries.length; i++) unionCavity2D = unionCavity2D.add(toolEntries[i].cs);

  const cb = unionCavity2D.bounds();
  const cavW = cb.max[0] - cb.min[0];
  const cavH = cb.max[1] - cb.min[1];
  const cavCx = (cb.min[0] + cb.max[0]) / 2;
  const cavCy = (cb.min[1] + cb.max[1]) / 2;

  const hasRimLabel =
    cfg.mode !== 'fit_test_ring' &&
    cfg.labelText.trim().length > 0 &&
    (cfg.labelPosition === 'front_rim' || cfg.labelPosition === 'back_rim');
  const labelBandMm = hasRimLabel ? cfg.labelSizeMm + 4.5 : 0;
  const shiftY =
    hasRimLabel && cfg.labelPosition === 'front_rim'
      ? labelBandMm / 2
      : hasRimLabel && cfg.labelPosition === 'back_rim'
      ? -labelBandMm / 2
      : 0;

  // Shift every tool cavity consistently
  const dxShift = -cavCx;
  const dyShift = -cavCy + shiftY;
  unionCavity2D = unionCavity2D.translate([dxShift, dyShift]);
  for (const te of toolEntries) {
    te.cs = te.cs.translate([dxShift, dyShift]);
    te.bodyOnlyCs = te.bodyOnlyCs.translate([dxShift, dyShift]);
  }

  const maxDepthMm = Math.max(...toolEntries.map((te) => te.depthMm));

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let mainSolids: any[] = [];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let inlaySolids: any[] = [];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let labelSolids: any[] = [];
  let gridUnits: [number, number, number] | undefined;
  let bonusPocketActive = false;

  if (cfg.mode === 'fit_test_ring') {
    const outer = unionCavity2D.offset(4.5, 'Round', 2, 16);
    const ring = Manifold.extrude(outer.subtract(unionCavity2D), 2.6);
    mainSolids = [ring];
  } else {
    const isGf = cfg.mode === 'gridfinity';
    let outerW = 0;
    let outerH = 0;
    let bodyTopZ = 0;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let solid: any;

    if (!isGf) {
      outerW = cavW + 2 * cfg.trayMarginMm;
      outerH = cavH + labelBandMm + 2 * cfg.trayMarginMm;
      bodyTopZ = Math.max(cfg.trayHeightMm, maxDepthMm + cfg.floorMinMm + (cfg.shadowboardInlay ? cfg.inlayThicknessMm : 0));
      solid = Manifold.extrude(roundedRectCS(CrossSection, outerW, outerH, 4.0, 20), bodyTopZ);
    } else {
      const wallMin = 3.6;
      const reqH = cavH + labelBandMm;
      const gx = cfg.autoGrid ? Math.max(1, Math.ceil((cavW + 2 * wallMin + 2 * GF_TOL) / GF_PITCH)) : Math.max(1, cfg.gridX);
      const gy = cfg.autoGrid ? Math.max(1, Math.ceil((reqH + 2 * wallMin + 2 * GF_TOL) / GF_PITCH)) : Math.max(1, cfg.gridY);

      outerW = gx * GF_PITCH - 2 * GF_TOL;
      outerH = gy * GF_PITCH - 2 * GF_TOL;
      const minBodyZ = GF_BASE_H + cfg.floorMinMm + maxDepthMm + (cfg.shadowboardInlay ? cfg.inlayThicknessMm : 0);
      const hu = Math.max(cfg.heightUnits, Math.ceil(minBodyZ / GF_UNIT_H));
      bodyTopZ = hu * GF_UNIT_H;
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
      solid = Manifold.union([...feetList, upper]);
      if (cfg.stackingLip) {
        solid = solid.add(buildStackingLip(Manifold, CrossSection, outerW, outerH, bodyTopZ));
      }
    }

    const willSplit = cfg.autoSplit && outerW > cfg.printerBedMm - 4;
    const extraAbove = isGf && cfg.stackingLip ? 6.0 : 1.5;

    // Cut each tool cavity at its individual depth + top entry chamfer + optional shadowboard floor + inside-cavity label!
    for (let idx = 0; idx < toolEntries.length; idx++) {
      const te = toolEntries[idx];
      const cavZ0 = bodyTopZ - te.depthMm;
      solid = solid.subtract(Manifold.extrude(te.cs, te.depthMm + extraAbove).translate([0, 0, cavZ0]));

      if (cfg.chamferMm > 0.15) {
        const chCut = buildTopChamferCut(Manifold, te.cs, bodyTopZ, Math.min(cfg.chamferMm, te.depthMm * 0.45), extraAbove);
        if (chCut) solid = solid.subtract(chCut);
      }

      // Check if this cavity gets an inside-cavity label (per-tool label, or main label when labelPosition === 'inside_cavity')
      const insideTxtStr =
        te.label ||
        (cfg.labelPosition === 'inside_cavity' && idx === 0 && cfg.labelText.trim() ? cfg.labelText.trim() : '');

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      let floorInlayMan: any = null;
      const inZ = cavZ0 - cfg.inlayThicknessMm;
      if (cfg.shadowboardInlay && !willSplit) {
        solid = solid.subtract(Manifold.extrude(te.cs, cfg.inlayThicknessMm + 0.1).translate([0, 0, inZ]));
        floorInlayMan = Manifold.extrude(te.cs.offset(-0.08, 'Round', 2, 10), cfg.inlayThicknessMm).translate([0, 0, inZ]);
      }

      if (insideTxtStr) {
        const tb = te.bodyOnlyCs.bounds();
        const tw = tb.max[0] - tb.min[0];
        const th = tb.max[1] - tb.min[1];
        const tcx = (tb.min[0] + tb.max[0]) / 2;
        const tcy = (tb.min[1] + tb.max[1]) / 2;
        const isTall = th > tw * 1.25;
        const availW = Math.max(8, (isTall ? th : tw) - 6);
        const targetH = Math.min(cfg.labelSizeMm, Math.max(4.0, (isTall ? tw : th) * 0.48));
        const txt = buildTextCrossSection(CrossSection, insideTxtStr, targetH, availW);
        if (txt) {
          let tCS = isTall ? txt.cs.rotate(90) : txt.cs;
          tCS = tCS.translate([tcx, tcy]).intersect(te.bodyOnlyCs.offset(-1.0, 'Round', 2, 8));
          if (tCS.area() > 1.0) {
            const tH = 0.6;
            const multiLbl = cfg.labelMulticolor && !willSplit;
            if (floorInlayMan) {
              // Embed crisp flush label directly inside the contrast floor!
              floorInlayMan = floorInlayMan.subtract(Manifold.extrude(tCS, cfg.inlayThicknessMm + 0.15).translate([0, 0, inZ - 0.05]));
              if (multiLbl) {
                labelSolids.push(Manifold.extrude(tCS, cfg.inlayThicknessMm).translate([0, 0, inZ]));
              } else {
                // Single-color contrast cutout shows bin body color through the floor!
                solid = solid.add(Manifold.extrude(tCS, cfg.inlayThicknessMm).translate([0, 0, inZ]));
              }
            } else if (multiLbl) {
              if (cfg.labelStyle === 'raised') {
                labelSolids.push(Manifold.extrude(tCS, tH).translate([0, 0, cavZ0]));
              } else {
                solid = solid.subtract(Manifold.extrude(tCS, tH + 0.1).translate([0, 0, cavZ0 - tH]));
                labelSolids.push(Manifold.extrude(tCS, tH).translate([0, 0, cavZ0 - tH]));
              }
            } else {
              solid = solid.subtract(Manifold.extrude(tCS, tH + 0.1).translate([0, 0, cavZ0 - tH]));
            }
          }
        }
      }

      if (floorInlayMan) inlaySolids.push(floorInlayMan);
    }

    // Bonus spare-parts pocket: automatically hollows unused deck space into a handy compartment (saves 20-35% PLA!)
    if (cfg.bonusPocket) {
      const lipSafe = isGf ? (cfg.stackingLip ? 4.8 : 3.0) : Math.max(3.5, cfg.trayMarginMm * 0.7);
      const innerW = outerW - 2 * lipSafe;
      const innerH = outerH - 2 * lipSafe;
      if (innerW > 18 && innerH > 18) {
        let free2D = roundedRectCS(CrossSection, innerW, innerH, 2.5, 14);
        free2D = free2D.subtract(unionCavity2D.offset(4.6, 'Round', 2, 10));
        if (hasRimLabel) {
          const bandH = labelBandMm + 3.0;
          const bandY = cfg.labelPosition === 'front_rim' ? -outerH / 2 + lipSafe + bandH / 2 : outerH / 2 - lipSafe - bandH / 2;
          free2D = free2D.subtract(CrossSection.square([outerW, bandH], true).translate([0, bandY]));
        }
        // Morphological opening removes narrow useless slivers (< 13 mm) and rounds corners to R5
        const opened = free2D.offset(-6.5, 'Round', 2, 10).offset(5.0, 'Round', 2, 12);
        if (opened.area() > 220) {
          const pocketDepth = Math.min(maxDepthMm, bodyTopZ - (isGf ? GF_BASE_H : 0) - cfg.floorMinMm);
          if (pocketDepth >= 6) {
            const pZ0 = bodyTopZ - pocketDepth;
            solid = solid.subtract(Manifold.extrude(opened, pocketDepth + extraAbove).translate([0, 0, pZ0]));
            if (cfg.chamferMm > 0.15) {
              const pch = buildTopChamferCut(Manifold, opened, bodyTopZ, Math.min(cfg.chamferMm, 1.4), extraAbove);
              if (pch) solid = solid.subtract(pch);
            }
            bonusPocketActive = true;
          }
        }
      }
    }

    // Rim label (front_rim or back_rim)
    if (hasRimLabel) {
      const lipMargin = isGf ? (cfg.stackingLip ? 4.2 : 2.5) : cfg.trayMarginMm * 0.75;
      const txt = buildTextCrossSection(CrossSection, cfg.labelText, cfg.labelSizeMm, outerW - 2 * lipMargin - 6);
      if (txt) {
        const labelY =
          cfg.labelPosition === 'front_rim'
            ? -outerH / 2 + lipMargin + txt.heightMm / 2 + 1.4
            : outerH / 2 - lipMargin - txt.heightMm / 2 - 1.4;
        const tCS = txt.cs.translate([0, labelY]);
        const tH = 0.6;
        const multiLabel = cfg.labelMulticolor && !willSplit;
        if (multiLabel && cfg.labelStyle === 'raised') {
          labelSolids.push(Manifold.extrude(tCS, tH).translate([0, 0, bodyTopZ]));
        } else if (multiLabel) {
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
  const fillFactor = cfg.mode === 'fit_test_ring' ? 0.65 : 0.3;
  const estGrams = Math.max(0.8, volCm3 * 1.24 * fillFactor);
  let filamentSwaps = 0;
  if (inlayParts.length > 0) filamentSwaps += 2;
  if (labelParts.length > 0) filamentSwaps += cfg.labelStyle === 'raised' && cfg.labelPosition !== 'inside_cavity' ? 1 : 3;
  const estMinutes = Math.max(3, Math.round(estGrams * 1.55 + filamentSwaps * 1.4));
  // Realistic PLA ~18 EUR/kg + ~0.04 EUR/h power
  const estCostEur = Number((estGrams * 0.018 + (estMinutes / 60) * 0.04).toFixed(2));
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
      estCostEur,
      filamentSwaps,
      fitsBed,
      splitPartsCount: mainParts.length,
      triangleCount: Math.round(totalTris),
      bonusPocketActive,
    },
  };
}

/**
 * Build matching official Gridfinity Skeletal Baseplate STL (`gx × gy`, 42 mm pitch, optional Ø6.2×2.2 magnets)!
 */
export async function buildGridfinityBaseplateBlob(gx: number, gy: number, withMagnets = true): Promise<Blob> {
  const wasm = await getManifold();
  const { Manifold, CrossSection } = wasm;

  const hTotal = withMagnets ? 6.8 : 4.65;
  const baseZ = withMagnets ? 2.15 : 0;

  const cellOuter = Manifold.extrude(CrossSection.square([GF_PITCH + 0.04, GF_PITCH + 0.04], true), hTotal);
  const cBot = roundedRectCS(CrossSection, 35.7, 35.7, 0.8, 12);
  const cMid = roundedRectCS(CrossSection, 37.3, 37.3, 1.6, 12);
  const cTop = roundedRectCS(CrossSection, 41.9, 41.9, 3.85, 16);

  const cutThrough = Manifold.extrude(cBot, hTotal + 1.0).translate([0, 0, -0.5]);
  const s0 = Manifold.extrude(cBot, 0.01).translate([0, 0, baseZ]);
  const s1 = Manifold.extrude(cMid, 0.01).translate([0, 0, baseZ + 0.7]);
  const s2 = Manifold.extrude(cMid, 1.8).translate([0, 0, baseZ + 0.7]);
  const s3 = Manifold.extrude(cMid, 0.01).translate([0, 0, baseZ + 2.5]);
  const s4 = Manifold.extrude(cTop, 0.2).translate([0, 0, baseZ + 4.65]);
  let cut = Manifold.union([cutThrough, Manifold.hull([s0, s1]), s2, Manifold.hull([s3, s4])]);

  if (withMagnets) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const mags: any[] = [];
    for (const sx of [-13, 13]) {
      for (const sy of [-13, 13]) {
        mags.push(Manifold.cylinder(2.2, 3.1, 3.1, 18).translate([sx, sy, baseZ - 2.0]));
      }
    }
    cut = cut.add(Manifold.union(mags));
  }

  const singleCell = cellOuter.subtract(cut);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const cells: any[] = [];
  for (let ix = 0; ix < gx; ix++) {
    for (let iy = 0; iy < gy; iy++) {
      cells.push(singleCell.translate([(ix - (gx - 1) / 2) * GF_PITCH, (iy - (gy - 1) / 2) * GF_PITCH, 0]));
    }
  }
  const plate = Manifold.union(cells);
  return buildBinaryStlBlob([extractMeshData(plate)]);
}

/**
 * Build custom-fit drawer edge spacers STL so Gridfinity grids never slide inside IKEA Alex / Malm / custom drawers!
 */
export async function buildDrawerSpacersBlob(drawerW: number, drawerD: number): Promise<Blob> {
  const wasm = await getManifold();
  const { Manifold, CrossSection } = wasm;

  const gx = Math.max(1, Math.floor(drawerW / GF_PITCH));
  const gy = Math.max(1, Math.floor(drawerD / GF_PITCH));
  const gapX = Math.max(0, drawerW - gx * GF_PITCH - 0.6);
  const gapY = Math.max(0, drawerD - gy * GF_PITCH - 0.6);
  const h = 4.65;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const parts: any[] = [];
  if (gapX >= 2.0) {
    const stripLen = Math.min(200, gy * GF_PITCH - 2);
    const strip = Manifold.extrude(roundedRectCS(CrossSection, gapX, stripLen, Math.min(1.5, gapX * 0.35), 10), h);
    parts.push(strip.translate([-gapX / 2 - 4, 0, 0]));
  }
  if (gapY >= 2.0) {
    const stripLen = Math.min(200, gx * GF_PITCH - 2);
    const strip = Manifold.extrude(roundedRectCS(CrossSection, stripLen, gapY, Math.min(1.5, gapY * 0.35), 10), h);
    parts.push(strip.translate([gapX + stripLen / 2 + 8, 0, 0]));
  }
  if (parts.length === 0) {
    throw new Error('Tu cajón es múltiplo exacto de 42 mm: no necesitas separadores.');
  }
  return buildBinaryStlBlob(parts.map(extractMeshData));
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
 * Packages body + contrast floor + text labels as <components> inside ONE assembly <object>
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
 <metadata name="Application">GridSnap-2.0</metadata>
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
      const rp = transformPoint(p, t.rotationDeg, t.mirrorX);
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
