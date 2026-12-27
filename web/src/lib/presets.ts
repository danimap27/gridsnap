import { Point2D, ToolTrace } from './types';
import { computeAutoFingerNotches } from './vision';

function roundedRectPts(w: number, h: number, r: number, segs = 6): Point2D[] {
  const rr = Math.min(r, w / 2 - 0.1, h / 2 - 0.1);
  const pts: Point2D[] = [];
  const corners = [
    [w / 2 - rr, h / 2 - rr, 0],
    [-w / 2 + rr, h / 2 - rr, Math.PI / 2],
    [-w / 2 + rr, -h / 2 + rr, Math.PI],
    [w / 2 - rr, -h / 2 + rr, (3 * Math.PI) / 2],
  ];
  for (const [cx, cy, a0] of corners) {
    for (let i = 0; i <= segs; i++) {
      const a = a0 + (i / segs) * (Math.PI / 2);
      pts.push({ x: cx + Math.cos(a) * rr, y: cy + Math.sin(a) * rr });
    }
  }
  return pts;
}

function circlePts(diam: number, segs = 28): Point2D[] {
  const r = diam / 2;
  const pts: Point2D[] = [];
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pts.push({ x: Math.cos(a) * r, y: Math.sin(a) * r });
  }
  return pts;
}

function makePresetTool(
  id: string,
  name: string,
  label: string,
  poly: Point2D[],
  depthMm: number
): ToolTrace {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of poly) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const sheetPoly = poly.map((p) => ({ x: 105 + p.x, y: 148.5 - p.y }));
  return {
    id: `preset_${id}_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
    name,
    rawSheetPolygonMm: sheetPoly,
    correctedSheetPolygonMm: sheetPoly,
    basePolygonMm: poly,
    polygonMm: poly,
    sheetCentroidMm: { x: 105, y: 148.5 },
    offsetX: 0,
    offsetY: 0,
    rotationDeg: 0,
    mirrorX: false,
    customDepthMm: depthMm,
    toolLabel: label,
    contourMode: 'free',
    objectHeightMm: depthMm,
    parallaxRatio: 1.0,
    maxParallaxShiftMm: 0,
    widthMm: maxX - minX,
    heightMm: maxY - minY,
    fingerNotches: computeAutoFingerNotches(poly, 9.5),
    createdAt: Date.now(),
  };
}

export interface StarterPresetDef {
  id: string;
  nameEs: string;
  nameEn: string;
  desc: string;
  build: () => ToolTrace;
}

export const STARTER_PRESETS: StarterPresetDef[] = [
  {
    id: 'wrench_10mm',
    nameEs: 'Llave fija 10 mm',
    nameEn: '10 mm Combo Wrench',
    desc: '140 × 22 mm',
    build: () => {
      const poly: Point2D[] = [
        { x: -68, y: -6 }, { x: -60, y: -11 }, { x: -48, y: -10 }, { x: -42, y: -5.5 },
        { x: 42, y: -5.5 }, { x: 50, y: -10 }, { x: 64, y: -9.5 }, { x: 70, y: -4.5 },
        { x: 70, y: 4.5 }, { x: 64, y: 9.5 }, { x: 50, y: 10 }, { x: 42, y: 5.5 },
        { x: -42, y: 5.5 }, { x: -48, y: 10 }, { x: -60, y: 11 }, { x: -68, y: 6 },
      ];
      return makePresetTool('wrench10', 'Llave 10 mm', '10mm', poly, 8);
    },
  },
  {
    id: 'hex_driver',
    nameEs: 'Destornillador precisión',
    nameEn: 'Precision Driver',
    desc: '132 × 18 mm',
    build: () => {
      const poly: Point2D[] = [
        { x: -66, y: -7 }, { x: -62, y: -9 }, { x: -2, y: -9 }, { x: 4, y: -5 },
        { x: 6, y: -2.6 }, { x: 63, y: -2.6 }, { x: 66, y: 0 }, { x: 63, y: 2.6 },
        { x: 6, y: 2.6 }, { x: 4, y: 5 }, { x: -2, y: 9 }, { x: -62, y: 9 }, { x: -66, y: 7 },
      ];
      return makePresetTool('driver', 'Destornillador', 'PH0', poly, 12);
    },
  },
  {
    id: 'usb_c_stick',
    nameEs: 'Pendrive USB / Dongle',
    nameEn: 'USB Flash Drive',
    desc: '56 × 18 mm',
    build: () => makePresetTool('usb', 'USB Drive', 'USB', roundedRectPts(56, 18, 4), 10),
  },
  {
    id: 'sd_card_pair',
    nameEs: 'Tarjeta SD',
    nameEn: 'SD Memory Card',
    desc: '32 × 24 mm',
    build: () => makePresetTool('sd', 'SD Card', 'SD', roundedRectPts(32, 24, 2.2), 6),
  },
  {
    id: 'aa_battery',
    nameEs: 'Pila AA / 18650',
    nameEn: 'AA Battery',
    desc: '51 × 14.5 mm',
    build: () => makePresetTool('aa', 'Pila AA', 'AA', roundedRectPts(51, 14.5, 4), 11),
  },
  {
    id: 'socket_13mm',
    nameEs: 'Vaso carraca 13 mm',
    nameEn: '13 mm Socket',
    desc: 'Ø 19 mm',
    build: () => makePresetTool('sock13', 'Vaso 13 mm', '13', circlePts(19.2), 18),
  },
  {
    id: 'flush_cutters',
    nameEs: 'Alicates corte 3D',
    nameEn: '3D Print Flush Cutters',
    desc: '130 × 48 mm',
    build: () => {
      const poly: Point2D[] = [
        { x: -65, y: -15 }, { x: -42, y: -22 }, { x: -12, y: -20 }, { x: 14, y: -10 },
        { x: 42, y: -8 }, { x: 65, y: -2 }, { x: 65, y: 2 }, { x: 42, y: 8 },
        { x: 14, y: 10 }, { x: -12, y: 20 }, { x: -42, y: 22 }, { x: -65, y: 15 },
        { x: -62, y: 8 }, { x: -24, y: 9 }, { x: -10, y: 0 }, { x: -24, y: -9 }, { x: -62, y: -8 },
      ];
      return makePresetTool('cutters', 'Alicates corte', 'CUT', poly, 12);
    },
  },
];
