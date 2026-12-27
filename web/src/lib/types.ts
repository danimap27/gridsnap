export type PaperType = 'A4' | 'LETTER';
export type BinMode = 'gridfinity' | 'flat_tray' | 'fit_test_ring';
export type BgMode = 'auto' | 'light' | 'dark';
export type ContourSnapMode = 'free' | 'smooth' | 'rect' | 'circle' | 'capsule';
export type LabelPosition = 'front_rim' | 'back_rim' | 'inside_cavity';
export type Lang = 'es' | 'en';

export interface Point2D {
  x: number;
  y: number;
}

export interface FingerNotch {
  x: number;
  y: number;
  radius: number;
}

export interface SamPoint {
  /** ROI pixel x coordinate */
  x: number;
  /** ROI pixel y coordinate */
  y: number;
  /** 1 = include (green +), 0 = exclude (red -) */
  label: 1 | 0;
}

export interface DetectedPaperScale {
  /** Multiplicative scale factor (e.g. 0.977 when printer shrunk to 97.7%) */
  scale: number;
  /** Equivalent printed length of the 100 mm calibration bar */
  barMm: number;
  scaleX: number;
  scaleY: number;
}

export interface ShadowSample {
  /** Normalized RGB chromaticity of the clicked shadow patch */
  nr: number;
  ng: number;
  nb: number;
  /** Relative darkness (0..1) of the clicked shadow patch */
  relDark: number;
}

export interface SheetSpec {
  name: PaperType;
  widthMm: number;
  heightMm: number;
  marginMm: number;
  markerSizeMm: number;
}

export const SHEETS: Record<PaperType, SheetSpec> = {
  A4: { name: 'A4', widthMm: 210, heightMm: 297, marginMm: 10, markerSizeMm: 24 },
  LETTER: { name: 'LETTER', widthMm: 215.9, heightMm: 279.4, marginMm: 10, markerSizeMm: 24 },
};

export interface CameraPose {
  camX: number;
  camY: number;
  camZ: number; // height above paper in mm (nominal before paperScale)
  tiltDeg: number;
  focalPx: number;
  mode: 'aruco' | 'manual_corners';
  markersFound: number;
  printerScalePct: number;
}

export interface ToolTrace {
  id: string;
  name: string;
  /** Raw polygon on Z=0 plane in exact nominal sheet mm coordinates (for 1:1 photo overlay) */
  rawSheetPolygonMm: Point2D[];
  /** Parallax-corrected polygon in exact nominal sheet mm coordinates (for 1:1 photo overlay) */
  correctedSheetPolygonMm: Point2D[];
  /** Unprocessed centered mm polygon before smoothing/primitive snap */
  basePolygonMm?: Point2D[];
  /** Final centered polygon in CAD XY coords (Y+ up) after smoothing/snap */
  polygonMm: Point2D[];
  /** Optional raw interior hole polygons (e.g. scissor finger rings) in nominal sheet mm */
  rawHoleSheetPolygonsMm?: Point2D[][];
  /** Optional centered interior island polygons in CAD XY coords (for optional solid pillars inside rings!) */
  holePolygonsMm?: Point2D[][];
  /** Centroid of corrected polygon in nominal sheet mm coordinates */
  sheetCentroidMm: Point2D;
  /** Offset & free rotation inside the multi-tool bin layout */
  offsetX: number;
  offsetY: number;
  rotationDeg: number;
  mirrorX?: boolean;
  /** Optional per-tool cavity depth override (falls back to binCfg.cavityDepthMm) */
  customDepthMm?: number | null;
  /** Optional per-tool label (shown inside cavity or when labeling individual tools) */
  toolLabel?: string;
  /** Contour refinement mode */
  contourMode?: ContourSnapMode;
  objectHeightMm: number;
  parallaxRatio: number; // 1.0 = flat top prism, 0.5 = cylindrical handle
  maxParallaxShiftMm: number;
  widthMm: number;
  heightMm: number;
  fingerNotches: FingerNotch[];
  createdAt: number;
}

export interface BinConfig {
  mode: BinMode;
  autoGrid: boolean;
  gridX: number;
  gridY: number;
  heightUnits: number; // 7 mm each
  trayHeightMm: number;
  trayMarginMm: number;
  cavityDepthMm: number;
  clearanceMm: number;
  chamferMm: number; // Top entry chamfer (0..2.4 mm)
  floorMinMm: number;
  magnets: boolean;
  screws: boolean;
  stackingLip: boolean;
  fingerNotches: boolean;
  keepIslands: boolean; // Keep solid central pillars inside big holes (e.g. scissor finger rings, rolls)
  bonusPocket: boolean; // Auto-hollow unused deck space into a spare parts pocket (saves PLA!)
  shadowboardInlay: boolean;
  inlayThicknessMm: number;
  bodyColor: string;
  inlayColor: string;
  printerBedMm: 180 | 220 | 256;
  autoSplit: boolean;
  labelText: string;
  labelSizeMm: number;
  labelStyle: 'flush' | 'raised';
  labelPosition: LabelPosition;
  labelMulticolor: boolean;
  labelColor: string;
}

export interface BuiltModelStats {
  mode: BinMode;
  gridUnits?: [number, number, number];
  extentsMm: [number, number, number];
  volumeCm3: number;
  estGramsPla: number;
  estMinutes: number;
  estCostEur: number;
  filamentSwaps: number;
  fitsBed: boolean;
  splitPartsCount: number;
  triangleCount: number;
  bonusPocketActive?: boolean;
}

export interface MeshGeometryData {
  positions: Float32Array;
  indices: Uint32Array;
}

export interface BuiltCadResult {
  mainParts: MeshGeometryData[];
  inlayParts: MeshGeometryData[];
  labelParts: MeshGeometryData[];
  stats: BuiltModelStats;
}

export interface DrawerPreset {
  id: string;
  name: string;
  widthMm: number;
  depthMm: number;
}

export const DRAWER_PRESETS: DrawerPreset[] = [
  { id: 'ikea_alex_narrow', name: 'IKEA Alex (estándar 36 cm)', widthMm: 292, depthMm: 520 },
  { id: 'ikea_alex_wide', name: 'IKEA Alex (ancho 67 cm)', widthMm: 600, depthMm: 425 },
  { id: 'ikea_malm', name: 'IKEA Malm (cajón 80 cm)', widthMm: 720, depthMm: 410 },
  { id: 'tool_cart', name: 'Carro taller (estándar)', widthMm: 560, depthMm: 400 },
  { id: 'custom', name: 'Personalizado', widthMm: 350, depthMm: 420 },
];
