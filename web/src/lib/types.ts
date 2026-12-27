export type PaperType = 'A4' | 'LETTER';
export type BinMode = 'gridfinity' | 'flat_tray' | 'fit_test_ring';

export interface Point2D {
  x: number;
  y: number;
}

export interface FingerNotch {
  x: number;
  y: number;
  radius: number;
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
  camZ: number; // height above paper in mm
  tiltDeg: number;
  focalPx: number;
  mode: 'aruco' | 'manual_corners';
  markersFound: number;
  printerScalePct: number;
}

export interface ToolTrace {
  id: string;
  name: string;
  /** Raw polygon on Z=0 plane in exact sheet mm coordinates (for 1:1 photo overlay) */
  rawSheetPolygonMm: Point2D[];
  /** Parallax-corrected polygon in exact sheet mm coordinates (for 1:1 photo overlay) */
  correctedSheetPolygonMm: Point2D[];
  /** Parallax-corrected polygon centered around (0,0) in CAD XY coords (Y+ up) */
  polygonMm: Point2D[];
  /** Centroid of corrected polygon in sheet mm coordinates */
  sheetCentroidMm: Point2D;
  /** Offset & rotation inside the multi-tool bin layout */
  offsetX: number;
  offsetY: number;
  rotationDeg: number;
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
  floorMinMm: number;
  magnets: boolean;
  screws: boolean;
  stackingLip: boolean;
  fingerNotches: boolean;
  shadowboardInlay: boolean;
  inlayThicknessMm: number;
  bodyColor: string;
  inlayColor: string;
  printerBedMm: 180 | 220 | 256;
  autoSplit: boolean;
  labelText: string;
  labelSizeMm: number;
  labelStyle: 'flush' | 'raised';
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
  fitsBed: boolean;
  splitPartsCount: number;
  triangleCount: number;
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
