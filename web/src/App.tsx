import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Brush,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Crop,
  Download,
  Eraser,
  FileDown,
  FileJson,
  FlipHorizontal,
  Github,
  Grid3X3,
  Languages,
  Layers,
  LayoutGrid,
  Magnet,
  Package,
  Pipette,
  Plus,
  RotateCw,
  Ruler,
  Scissors,
  Sparkles,
  Trash2,
  Type,
  Upload,
  Wrench,
  X,
} from 'lucide-react';
import {
  BgMode,
  BinConfig,
  BinMode,
  BuiltCadResult,
  ContourSnapMode,
  DRAWER_PRESETS,
  LabelPosition,
  Lang,
  PaperType,
  Point2D,
  SamPoint,
  ToolTrace,
} from './lib/types';
import { detectInitialLang, STRINGS } from './lib/i18n';
import { STARTER_PRESETS } from './lib/presets';
import { generateSyntheticDemoCanvas } from './lib/aruco';
import {
  autoPackTools,
  calibrateAndRectifyPhoto,
  extractToolsFromWorkspace,
  recomputeToolParallax,
  RectifiedWorkspace,
  rescoreWorkspaceBg,
  sampleShadowAtRoiPixel,
  thresholdAndCleanMask,
} from './lib/vision';
import {
  applyNeuralScoreToWorkspace,
  NeuralLoadState,
  preloadNeuralModel,
  runNeuralSegmentation,
  subscribeNeuralLoadState,
} from './lib/neuralSeg';
import {
  decodeSamPoints,
  encodeSamImage,
  SamEncodedImage,
  SamLoadState,
} from './lib/samSeg';
import {
  buildBinaryStlBlob,
  buildCadInBrowser,
  buildDrawerSpacersBlob,
  buildGridfinityBaseplateBlob,
  buildMulticolor3mfBlob,
  buildSvg1to1Blob,
} from './lib/cadEngine';
import { downloadCalibrationPdf, GRIDSNAP_GITHUB_URL } from './lib/pdfSheet';
import { Viewport3D } from './components/Viewport3D';
import { ContourEditor2D } from './components/ContourEditor2D';
import { PlateLayoutEditor2D } from './components/PlateLayoutEditor2D';
import { ManualCornerModal } from './components/ManualCornerModal';
import { LiveCameraModal } from './components/LiveCameraModal';

const LIB_STORAGE_KEY = 'gridsnap_tool_library_v1';

const DEFAULT_BIN: BinConfig = {
  mode: 'gridfinity',
  autoGrid: true,
  gridX: 3,
  gridY: 2,
  heightUnits: 3,
  trayHeightMm: 18,
  trayMarginMm: 6,
  cavityDepthMm: 12,
  clearanceMm: 0.6,
  chamferMm: 1.0,
  floorMinMm: 2.0,
  magnets: true,
  screws: false,
  stackingLip: true,
  fingerNotches: true,
  keepIslands: false,
  bonusPocket: false,
  shadowboardInlay: true,
  inlayThicknessMm: 0.6,
  bodyColor: '#292524',
  inlayColor: '#f59e0b',
  printerBedMm: 220,
  autoSplit: true,
  labelText: '',
  labelSizeMm: 7.5,
  labelStyle: 'flush',
  labelPosition: 'front_rim',
  labelMulticolor: true,
  labelColor: '#f59e0b',
};

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export default function App() {
  const [lang, setLang] = useState<Lang>(detectInitialLang);
  const t = STRINGS[lang];

  const [paper, setPaper] = useState<PaperType>('A4');
  const [bgMode, setBgMode] = useState<BgMode>('auto');
  const [contourMode, setContourMode] = useState<ContourSnapMode>('free');
  const [measuredBarInput, setMeasuredBarInput] = useState<string>('100');
  const [measuredBarMm, setMeasuredBarMm] = useState<number>(100);
  const [workspace, setWorkspace] = useState<RectifiedWorkspace | null>(null);
  const [segEngine, setSegEngine] = useState<'neural' | 'sam' | 'classic'>('neural');
  const [neuralState, setNeuralState] = useState<NeuralLoadState>('idle');
  const [neuralRunning, setNeuralRunning] = useState<boolean>(false);
  const [neuralMs, setNeuralMs] = useState<number | null>(null);
  const [neuralRefineZoom, setNeuralRefineZoom] = useState<boolean>(true);
  const [samState, setSamState] = useState<SamLoadState>('idle');
  const [samPoints, setSamPoints] = useState<SamPoint[]>([]);
  const [samMaskChoice, setSamMaskChoice] = useState<'auto' | 0 | 1 | 2>('auto');
  const [samSelectedMask, setSamSelectedMask] = useState<0 | 1 | 2>(0);
  const [samMaskStats, setSamMaskStats] = useState<{ iou: number; areaPct: number }[]>([]);
  const [samMs, setSamMs] = useState<number | null>(null);
  const [shadowRejection, setShadowRejection] = useState<number>(65);
  const [edgeAssist, setEdgeAssist] = useState<boolean>(false);
  const [threshold, setThreshold] = useState<number>(128);
  const [objectHeightMm, setObjectHeightMm] = useState<number>(12);
  const [parallaxRatio, setParallaxRatio] = useState<number>(1.0);
  const [brushMode, setBrushMode] = useState<'none' | 'add' | 'erase' | 'sample_shadow' | 'sam_add' | 'sam_remove'>('none');
  const [brushRadiusMm, setBrushRadiusMm] = useState<number>(4);

  const [scannedTools, setScannedTools] = useState<ToolTrace[]>([]);
  const [plateTools, setPlateTools] = useState<ToolTrace[]>([]);
  const [library, setLibrary] = useState<ToolTrace[]>(() => {
    try {
      return JSON.parse(localStorage.getItem(LIB_STORAGE_KEY) || '[]');
    } catch {
      return [];
    }
  });

  const [binCfg, setBinCfg] = useState<BinConfig>(DEFAULT_BIN);
  const [cad, setCad] = useState<BuiltCadResult | null>(null);
  const [cadLoading, setCadLoading] = useState(false);
  const [activeView, setActiveView] = useState<'split' | '2d' | 'layout' | '3d'>('split');
  const [statusMsg, setStatusMsg] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string>('');

  // Modals & Drawer planner (auto-open guided camera when scanned from the printed sheet QR ?camera=1!)
  const [showCameraModal, setShowCameraModal] = useState<boolean>(() => {
    try {
      const p = new URLSearchParams(window.location.search);
      return p.get('camera') === '1' || p.get('scan') === '1';
    } catch {
      return false;
    }
  });
  const [showCornerModal, setShowCornerModal] = useState(false);
  const [showPresetModal, setShowPresetModal] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerPresetId, setDrawerPresetId] = useState('ikea_alex_narrow');
  const [drawerW, setDrawerW] = useState(292);
  const [drawerD, setDrawerD] = useState(520);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const jsonImportRef = useRef<HTMLInputElement>(null);
  const segJobRef = useRef<number>(0);
  const rawNeuralScoreRef = useRef<Uint8Array | null>(null);
  const classicalScoreRef = useRef<Uint8Array | null>(null);
  const samEncodedRef = useRef<SamEncodedImage | null>(null);
  const samJobRef = useRef<number>(0);
  const baseStatusRef = useRef<string>('');

  // Subscribe to U²-Netp local AI loader & warm up quietly in background so first photo runs in ~250 ms!
  useEffect(() => {
    const unsub = subscribeNeuralLoadState(setNeuralState);
    const timer = window.setTimeout(() => preloadNeuralModel(), 700);
    return () => {
      unsub();
      window.clearTimeout(timer);
    };
  }, []);

  const toggleLang = () => {
    const next: Lang = lang === 'es' ? 'en' : 'es';
    setLang(next);
    try {
      localStorage.setItem('gridsnap_lang_v1', next);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    try {
      localStorage.setItem(LIB_STORAGE_KEY, JSON.stringify(library.slice(0, 40)));
    } catch {
      // ignore
    }
  }, [library]);

  const paperScale = Math.max(
    0.75,
    Math.min(1.25, (Number.isFinite(measuredBarMm) && measuredBarMm > 0 ? measuredBarMm : 100) / 100)
  );

  // Run U²-Netp (with optional 2-Pass Zoom HD + TTA Flip) + Guided Filter asynchronously
  const triggerNeuralOnWorkspace = (
    wsBase: RectifiedWorkspace,
    classicalMap: Uint8Array,
    heightMm: number,
    scale: number,
    baseStatus: string,
    refineZoom = neuralRefineZoom
  ) => {
    const jobId = ++segJobRef.current;
    setNeuralRunning(true);
    setNeuralMs(null);
    void runNeuralSegmentation(wsBase.roiData, wsBase.pxPerMm, {
      refineZoom,
      ttaFlip: refineZoom,
    })
      .then(({ neuralScoreMap, elapsedMs, zoomCount }) => {
        if (segJobRef.current !== jobId) return;
        rawNeuralScoreRef.current = neuralScoreMap;
        const neuralWs = applyNeuralScoreToWorkspace(wsBase, neuralScoreMap, classicalMap, true);
        setWorkspace(neuralWs);
        setThreshold(neuralWs.defaultThreshold);
        const extracted = extractToolsFromWorkspace(neuralWs, heightMm, parallaxRatio, 0.55, scale, contourMode);
        setScannedTools(extracted);
        setPlateTools(extracted);
        setNeuralMs(elapsedMs);
        const tag = zoomCount > 0 ? 'IA U²-Net 2×' : 'IA U²-Net';
        setStatusMsg(`${baseStatus} · ${tag} ${elapsedMs} ms`);
      })
      .catch(() => {
        // Gracefully stay on the already-rendered classical contour if WASM is blocked
      })
      .finally(() => {
        if (segJobRef.current === jobId) setNeuralRunning(false);
      });
  };

  // Encode current ROI once with SlimSAM-77 (13.8 MB Apache-2.0, cached offline) and decode any tap points!
  const ensureSamEncodedAndDecode = async (
    wsTarget: RectifiedWorkspace,
    pts: SamPoint[],
    choice: 'auto' | 0 | 1 | 2,
    heightMm = objectHeightMm,
    scale = paperScale
  ) => {
    const myJob = ++samJobRef.current;
    try {
      let enc = samEncodedRef.current;
      if (!enc || enc.roiW !== wsTarget.roiData.width || enc.roiH !== wsTarget.roiData.height) {
        setSamState(samState === 'idle' ? 'downloading' : 'encoding');
        enc = await encodeSamImage(wsTarget.roiData);
        if (samJobRef.current !== myJob) return;
        samEncodedRef.current = enc;
      }
      setSamState('ready');
      if (pts.length === 0) return;

      const dec = await decodeSamPoints(enc, pts, wsTarget.roiData, wsTarget.pxPerMm, choice);
      if (samJobRef.current !== myJob) return;
      setSamSelectedMask(dec.selectedMaskIdx);
      setSamMaskStats(dec.maskStats);
      setSamMs(dec.decodeMs);
      const classicalMap = classicalScoreRef.current ?? wsTarget.scoreMap;
      const samWs = applyNeuralScoreToWorkspace(wsTarget, dec.samScoreMap, classicalMap, false);
      setWorkspace(samWs);
      setThreshold(samWs.defaultThreshold);
      const extracted = extractToolsFromWorkspace(samWs, heightMm, parallaxRatio, 0.55, scale, contourMode);
      setScannedTools(extracted);
      setPlateTools(extracted);
      if (baseStatusRef.current) {
        setStatusMsg(`${baseStatusRef.current} · SlimSAM ${dec.decodeMs} ms`);
      }
    } catch (e) {
      if (samJobRef.current === myJob) {
        setSamState('error');
        setErrorMsg(e instanceof Error ? e.message : 'Error cargando SlimSAM');
      }
    }
  };

  const handleSamPointAdd = (pt: SamPoint) => {
    if (!workspace) return;
    const nextPts = [...samPoints, pt];
    setSamPoints(nextPts);
    void ensureSamEncodedAndDecode(workspace, nextPts, samMaskChoice);
  };

  const handleSamUndo = () => {
    if (!workspace || samPoints.length === 0) return;
    const nextPts = samPoints.slice(0, -1);
    setSamPoints(nextPts);
    if (nextPts.length > 0) {
      void ensureSamEncodedAndDecode(workspace, nextPts, samMaskChoice);
    }
  };

  const handleSamClear = () => {
    setSamPoints([]);
    setSamMaskStats([]);
    setSamMs(null);
  };

  const handleSamAutoCenter = () => {
    if (!workspace) return;
    const pt: SamPoint = {
      x: Math.round(workspace.roiData.width / 2),
      y: Math.round(workspace.roiData.height / 2),
      label: 1,
    };
    const nextPts = [pt];
    setSamPoints(nextPts);
    void ensureSamEncodedAndDecode(workspace, nextPts, samMaskChoice);
  };

  const handleSamMaskChoiceChange = (nextChoice: 'auto' | 0 | 1 | 2) => {
    setSamMaskChoice(nextChoice);
    if (!workspace || samPoints.length === 0) return;
    void ensureSamEncodedAndDecode(workspace, samPoints, nextChoice);
  };

  // Process an HTMLCanvasElement through full ArUco + pose + neural/SAM/classical segmentation pipeline
  const runCalibrationOnCanvas = (
    srcCanvas: HTMLCanvasElement,
    defaultH = objectHeightMm,
    scaleOverride?: number,
    manualCornersPx?: Point2D[],
    openCornersOnFail = false
  ) => {
    setErrorMsg('');
    try {
      const s = scaleOverride ?? paperScale;
      const ws = calibrateAndRectifyPhoto(srcCanvas, paper, manualCornersPx, 4.5, bgMode, shadowRejection, edgeAssist);
      classicalScoreRef.current = ws.scoreMap;
      rawNeuralScoreRef.current = null;
      samEncodedRef.current = null;
      setSamPoints([]);
      setSamMaskStats([]);
      setSamMs(null);
      setWorkspace(ws);
      setThreshold(ws.defaultThreshold);
      const extracted = extractToolsFromWorkspace(ws, defaultH, parallaxRatio, 0.55, s, contourMode);
      setScannedTools(extracted);
      setPlateTools(extracted);
      const bgLabel = ws.resolvedBgMode === 'dark' ? (lang === 'es' ? 'fondo oscuro' : 'dark mat') : '';
      const baseStatus =
        ws.pose.mode === 'aruco'
          ? `${ws.pose.markersFound}/4 ArUco OK · Z=${Math.round(ws.pose.camZ * s)} mm (${ws.pose.tiltDeg.toFixed(1)}°)${bgLabel ? ` · ${bgLabel}` : ''}`
          : `${lang === 'es' ? 'Esquinas manuales' : 'Manual corners'} (${paper})${bgLabel ? ` · ${bgLabel}` : ''}`;
      baseStatusRef.current = baseStatus;
      setStatusMsg(baseStatus);
      if (openCornersOnFail && !manualCornersPx && ws.pose.mode === 'manual_corners') {
        setShowCornerModal(true);
      }
      if (segEngine === 'neural') {
        triggerNeuralOnWorkspace(ws, ws.scoreMap, defaultH, s, baseStatus);
      } else if (segEngine === 'sam') {
        setBrushMode('sam_add');
        void ensureSamEncodedAndDecode(ws, [], samMaskChoice, defaultH, s);
      }
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Error procesando imagen');
    }
  };

  // Toggle between Neural Auto (U²-Net 2x), Magic-Tap SlimSAM, and Classic engine live without re-uploading!
  const handleSegEngineChange = (nextEngine: 'neural' | 'sam' | 'classic') => {
    setSegEngine(nextEngine);
    if (nextEngine !== 'sam' && (brushMode === 'sam_add' || brushMode === 'sam_remove')) {
      setBrushMode('none');
    }
    if (!workspace) return;
    if (nextEngine === 'classic') {
      segJobRef.current++;
      samJobRef.current++;
      setNeuralRunning(false);
      const updatedWs = rescoreWorkspaceBg(workspace, bgMode, shadowRejection, workspace.shadowSamples, edgeAssist);
      classicalScoreRef.current = updatedWs.scoreMap;
      setWorkspace(updatedWs);
      setThreshold(updatedWs.defaultThreshold);
      const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
      setScannedTools(extracted);
      setPlateTools(extracted);
      if (baseStatusRef.current) setStatusMsg(baseStatusRef.current);
      return;
    }
    if (nextEngine === 'sam') {
      segJobRef.current++;
      setNeuralRunning(false);
      if (activeView === '3d' || activeView === 'layout') setActiveView('split');
      setBrushMode('sam_add');
      void ensureSamEncodedAndDecode(workspace, samPoints, samMaskChoice);
      return;
    }
    // Switch to Neural AI (U²-Net 2x)
    const classicalMap = classicalScoreRef.current ?? workspace.scoreMap;
    if (rawNeuralScoreRef.current && rawNeuralScoreRef.current.length === workspace.roiData.width * workspace.roiData.height) {
      const neuralWs = applyNeuralScoreToWorkspace(workspace, rawNeuralScoreRef.current, classicalMap, true);
      setWorkspace(neuralWs);
      setThreshold(neuralWs.defaultThreshold);
      const extracted = extractToolsFromWorkspace(neuralWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
      setScannedTools(extracted);
      setPlateTools(extracted);
      if (baseStatusRef.current && neuralMs != null) {
        setStatusMsg(`${baseStatusRef.current} · ${neuralRefineZoom ? 'IA U²-Net 2×' : 'IA U²-Net'} ${neuralMs} ms`);
      }
    } else {
      triggerNeuralOnWorkspace(workspace, classicalMap, objectHeightMm, paperScale, baseStatusRef.current || statusMsg);
    }
  };

  // Toggle 2-Pass Crop-and-Refine Zoom HD + TTA Flip live
  const handleNeuralRefineZoomToggle = (nextZoom: boolean) => {
    setNeuralRefineZoom(nextZoom);
    rawNeuralScoreRef.current = null;
    if (workspace && segEngine === 'neural') {
      const classicalMap = classicalScoreRef.current ?? workspace.scoreMap;
      triggerNeuralOnWorkspace(workspace, classicalMap, objectHeightMm, paperScale, baseStatusRef.current || statusMsg, nextZoom);
    }
  };

  const handleLoadDemo = () => {
    const demoCanvas = generateSyntheticDemoCanvas(paper);
    setMeasuredBarInput('100');
    setMeasuredBarMm(100);
    setObjectHeightMm(24);
    setParallaxRatio(1.0);
    setContourMode('free');
    runCalibrationOnCanvas(demoCanvas, 24, 1.0, undefined, false);
  };

  const handleFileUpload = (file: File) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const maxDim = 1800;
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      const c = document.createElement('canvas');
      c.width = Math.round(img.width * scale);
      c.height = Math.round(img.height * scale);
      c.getContext('2d')!.drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      runCalibrationOnCanvas(c, objectHeightMm, undefined, undefined, true);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setErrorMsg(lang === 'es' ? 'No se pudo leer la imagen.' : 'Could not read image.');
    };
    img.src = url;
  };

  // Switch light / dark mat background polarity live
  const handleBgModeChange = (nextBg: BgMode) => {
    setBgMode(nextBg);
    if (!workspace) return;
    const classicalWs = rescoreWorkspaceBg(workspace, nextBg, shadowRejection, workspace.shadowSamples, edgeAssist);
    classicalScoreRef.current = classicalWs.scoreMap;
    const updatedWs =
      segEngine === 'neural' && rawNeuralScoreRef.current
        ? applyNeuralScoreToWorkspace(classicalWs, rawNeuralScoreRef.current, classicalWs.scoreMap)
        : classicalWs;
    setWorkspace(updatedWs);
    setThreshold(updatedWs.defaultThreshold);
    const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Live Anti-Shadow Chromaticity Filter strength (0..100%)
  const handleShadowRejectionChange = (nextRej: number) => {
    setShadowRejection(nextRej);
    if (!workspace) return;
    const updatedWs = rescoreWorkspaceBg(workspace, bgMode, nextRej, workspace.shadowSamples, edgeAssist);
    setWorkspace(updatedWs);
    setThreshold(updatedWs.defaultThreshold);
    const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Toggle Canny-style sharp-edge closure assist (white / pastel / metallic tools!)
  const handleEdgeAssistChange = (nextEdge: boolean) => {
    setEdgeAssist(nextEdge);
    if (!workspace) return;
    const updatedWs = rescoreWorkspaceBg(workspace, bgMode, shadowRejection, workspace.shadowSamples, nextEdge);
    setWorkspace(updatedWs);
    setThreshold(updatedWs.defaultThreshold);
    const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Eyedropper click on a cast shadow in the 2D photo -> excludes that shadow tint/brightness everywhere!
  const handlePickShadowPixel = (px: number, py: number) => {
    if (!workspace) return;
    const sample = sampleShadowAtRoiPixel(workspace, px, py);
    const nextSamples = [...workspace.shadowSamples, sample];
    const classicalWs = rescoreWorkspaceBg(workspace, bgMode, shadowRejection, nextSamples, edgeAssist);
    classicalScoreRef.current = classicalWs.scoreMap;
    const updatedWs =
      segEngine === 'neural' && rawNeuralScoreRef.current
        ? applyNeuralScoreToWorkspace(classicalWs, rawNeuralScoreRef.current, classicalWs.scoreMap)
        : classicalWs;
    setWorkspace(updatedWs);
    setThreshold(updatedWs.defaultThreshold);
    const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
    setScannedTools(extracted);
    setPlateTools(extracted);
    setBrushMode('none');
  };

  const handleClearShadowSamples = () => {
    if (!workspace) return;
    const classicalWs = rescoreWorkspaceBg(workspace, bgMode, shadowRejection, [], edgeAssist);
    classicalScoreRef.current = classicalWs.scoreMap;
    const updatedWs =
      segEngine === 'neural' && rawNeuralScoreRef.current
        ? applyNeuralScoreToWorkspace(classicalWs, rawNeuralScoreRef.current, classicalWs.scoreMap)
        : classicalWs;
    setWorkspace(updatedWs);
    setThreshold(updatedWs.defaultThreshold);
    const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Switch contour refinement (free / smooth / rect / circle / capsule) live
  const handleContourModeChange = (nextMode: ContourSnapMode) => {
    setContourMode(nextMode);
    if (!workspace) return;
    const updScanned = scannedTools.map((tool) =>
      recomputeToolParallax(tool, workspace.pose, objectHeightMm, parallaxRatio, paperScale, nextMode)
    );
    setScannedTools(updScanned);
    setPlateTools((prev) =>
      prev.map((p) => {
        const match = updScanned.find((u) => u.id === p.id);
        return match
          ? {
              ...match,
              offsetX: p.offsetX,
              offsetY: p.offsetY,
              rotationDeg: p.rotationDeg,
              mirrorX: p.mirrorX,
              customDepthMm: p.customDepthMm,
              toolLabel: p.toolLabel,
            }
          : p;
      })
    );
  };

  // Re-threshold mask live when slider changes
  const handleThresholdChange = (newT: number) => {
    setThreshold(newT);
    if (!workspace) return;
    const { width, height } = workspace.roiData;
    const updatedMask = thresholdAndCleanMask(workspace.scoreMap, width, height, newT);
    const updatedWs = { ...workspace, mask: updatedMask };
    setWorkspace(updatedWs);
    const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Re-extract after brush paint/erase stroke
  const handleMaskStrokeEnd = () => {
    if (!workspace) return;
    const extracted = extractToolsFromWorkspace(workspace, objectHeightMm, parallaxRatio, 0.55, paperScale, contourMode);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Recompute parallax live when height slider changes
  const handleHeightParallaxChange = (newH: number, newRatio: number) => {
    setObjectHeightMm(newH);
    setParallaxRatio(newRatio);
    if (!workspace) return;
    const updScanned = scannedTools.map((tool) =>
      recomputeToolParallax(tool, workspace.pose, newH, newRatio, paperScale)
    );
    setScannedTools(updScanned);
    setPlateTools((prev) =>
      prev.map((p) => {
        const match = updScanned.find((u) => u.id === p.id);
        return match
          ? {
              ...match,
              offsetX: p.offsetX,
              offsetY: p.offsetY,
              rotationDeg: p.rotationDeg,
              mirrorX: p.mirrorX,
              customDepthMm: p.customDepthMm,
              toolLabel: p.toolLabel,
            }
          : p;
      })
    );
  };

  // Recompute physical scale live when user enters actual measured length of the printed 100 mm bar
  const handleMeasuredBarChange = (text: string) => {
    setMeasuredBarInput(text);
    const parsed = parseFloat(text.replace(',', '.'));
    if (!Number.isFinite(parsed) || parsed < 75 || parsed > 125) return;
    setMeasuredBarMm(parsed);
    const s = parsed / 100;
    if (!workspace) return;
    const updScanned = scannedTools.map((tool) =>
      recomputeToolParallax(tool, workspace.pose, objectHeightMm, parallaxRatio, s)
    );
    setScannedTools(updScanned);
    setPlateTools((prev) =>
      prev.map((p) => {
        const match = updScanned.find((u) => u.id === p.id);
        return match
          ? {
              ...match,
              offsetX: p.offsetX,
              offsetY: p.offsetY,
              rotationDeg: p.rotationDeg,
              mirrorX: p.mirrorX,
              customDepthMm: p.customDepthMm,
              toolLabel: p.toolLabel,
            }
          : p;
      })
    );
    if (workspace.pose.mode === 'aruco') {
      setStatusMsg(
        `${workspace.pose.markersFound}/4 ArUco OK · Z=${Math.round(workspace.pose.camZ * s)} mm (${workspace.pose.tiltDeg.toFixed(1)}°)`
      );
    }
  };

  // Rebuild 3D Manifold WASM model whenever plateTools or binCfg changes (debounced 140ms)
  useEffect(() => {
    if (plateTools.length === 0) {
      setCad(null);
      return;
    }
    let cancelled = false;
    setCadLoading(true);
    const timer = setTimeout(async () => {
      try {
        const res = await buildCadInBrowser(plateTools, binCfg);
        if (!cancelled) {
          setCad(res);
          setErrorMsg('');
        }
      } catch (e) {
        if (!cancelled) setErrorMsg(e instanceof Error ? e.message : 'Error generando CAD 3D');
      } finally {
        if (!cancelled) setCadLoading(false);
      }
    }, 140);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [plateTools, binCfg]);

  const maxParallaxMm = useMemo(
    () => (plateTools.length ? Math.max(...plateTools.map((x) => x.maxParallaxShiftMm)) : 0),
    [plateTools]
  );

  const handleSaveToLibrary = (tool: ToolTrace) => {
    const label = prompt(lang === 'es' ? 'Nombre para guardar en tu librería local:' : 'Name for your local library:', tool.name) || tool.name;
    const saved: ToolTrace = { ...tool, id: `lib_${Date.now()}`, name: label, offsetX: 0, offsetY: 0, rotationDeg: 0 };
    setLibrary((prev) => [saved, ...prev]);
  };

  const handleAddToolToPlate = (tool: ToolTrace) => {
    const nextList = [
      ...plateTools,
      {
        ...tool,
        id: `plate_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        offsetX: 0,
        offsetY: plateTools.length * 38,
      },
    ];
    setPlateTools(nextList.length > 1 ? autoPackTools(nextList) : nextList);
  };

  const handleAutoPack = () => {
    if (!plateTools.length) return;
    setPlateTools(autoPackTools(plateTools));
  };

  const handleExportProjectJson = () => {
    const payload = {
      app: 'GridSnap',
      version: 2,
      exportedAt: new Date().toISOString(),
      binCfg,
      plateTools,
      library,
    };
    triggerDownload(
      new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }),
      'gridsnap_project.gridsnap.json'
    );
  };

  const handleImportProjectJson = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const data = JSON.parse(String(reader.result || '{}'));
        if (Array.isArray(data.library)) setLibrary(data.library);
        if (Array.isArray(data.plateTools) && data.plateTools.length > 0) setPlateTools(data.plateTools);
        if (data.binCfg && typeof data.binCfg === 'object') setBinCfg((prev) => ({ ...prev, ...data.binCfg }));
        setErrorMsg('');
      } catch {
        setErrorMsg(lang === 'es' ? 'Archivo JSON no válido.' : 'Invalid JSON project file.');
      }
    };
    reader.readAsText(file);
  };

  const handleQuickFitRingDownload = async () => {
    if (!plateTools.length) return;
    const ringCad = await buildCadInBrowser(plateTools, { ...binCfg, mode: 'fit_test_ring' });
    triggerDownload(buildBinaryStlBlob(ringCad.mainParts), 'GridSnap_FitTestRing_3min.stl');
  };

  const handleBaseplateDownload = async () => {
    const gx = cad?.stats.gridUnits?.[0] ?? binCfg.gridX;
    const gy = cad?.stats.gridUnits?.[1] ?? binCfg.gridY;
    try {
      const blob = await buildGridfinityBaseplateBlob(gx, gy, binCfg.magnets);
      triggerDownload(blob, `GridSnap_Baseplate_${gx}x${gy}.stl`);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Error baseplate');
    }
  };

  const handleDrawerSpacersDownload = async () => {
    try {
      const blob = await buildDrawerSpacersBlob(drawerW, drawerD);
      triggerDownload(blob, `GridSnap_DrawerSpacers_${drawerW}x${drawerD}.stl`);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Error spacers');
    }
  };

  const drawerGx = Math.max(1, Math.floor(drawerW / 42));
  const drawerGy = Math.max(1, Math.floor(drawerD / 42));
  const drawerGapX = Math.max(0, drawerW - drawerGx * 42);
  const drawerGapY = Math.max(0, drawerD - drawerGy * 42);

  // Compute active color count for the 3MF button dynamically
  const hasAnyLabelText =
    binCfg.labelText.trim().length > 0 || plateTools.some((pt) => (pt.toolLabel || '').trim().length > 0);
  const hasFloorInlay = binCfg.mode !== 'fit_test_ring' && binCfg.shadowboardInlay;
  const hasMultiLabel = binCfg.mode !== 'fit_test_ring' && binCfg.labelMulticolor && hasAnyLabelText;
  const labelUsesThird =
    hasFloorInlay && hasMultiLabel && binCfg.labelColor.toLowerCase() !== binCfg.inlayColor.toLowerCase();
  const activeColorCount =
    1 + (hasFloorInlay ? 1 : 0) + (hasMultiLabel && (!hasFloorInlay || labelUsesThird) ? 1 : 0);

  return (
    <div className="flex min-h-screen flex-col bg-stone-950 text-stone-100">
      {/* Top Precision Header (non-sticky on narrow phones so viewport has max space!) */}
      <header className="md:sticky md:top-0 z-20 flex flex-wrap items-center justify-between gap-2 border-b border-stone-800 bg-stone-950/90 px-3 sm:px-4 py-2 sm:py-2.5 backdrop-blur-md">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 sm:h-9 sm:w-9 items-center justify-center rounded-lg bg-amber-500 text-stone-950 shadow-sm shadow-amber-500/30">
            <Grid3X3 className="h-4 w-4 sm:h-5 sm:w-5 stroke-[2.4]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-stone-50">GridSnap</h1>
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-mono font-semibold text-emerald-300 border border-emerald-500/30">
                {t.badgeLocal}
              </span>
            </div>
            <p className="hidden sm:block text-[11px] text-stone-400">{t.tagline}</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={toggleLang}
            className="flex items-center gap-1 rounded-lg border border-stone-700 bg-stone-900 px-2.5 py-1.5 font-mono text-xs font-semibold text-stone-200 hover:border-amber-500/60 cursor-pointer"
            title="Switch Español / English"
          >
            <Languages className="h-3.5 w-3.5 text-amber-400" />
            {lang.toUpperCase()}
          </button>
          <a
            href={GRIDSNAP_GITHUB_URL}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-900 px-2.5 py-1.5 text-xs font-medium text-stone-200 hover:border-stone-500 hover:bg-stone-800"
          >
            <Github className="h-3.5 w-3.5 text-stone-300" />
            GitHub
          </a>
          <button
            onClick={() => downloadCalibrationPdf(paper)}
            className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-900 px-2.5 py-1.5 text-xs font-medium text-stone-200 hover:border-stone-500 hover:bg-stone-800 cursor-pointer"
          >
            <FileDown className="h-3.5 w-3.5 text-amber-400" />
            {t.btnPdf} {paper}
          </button>
          <button
            onClick={() => setShowPresetModal(true)}
            className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-900 px-2.5 py-1.5 text-xs font-medium text-stone-200 hover:border-amber-500/60 hover:bg-stone-800 cursor-pointer"
          >
            <Wrench className="h-3.5 w-3.5 text-sky-400" />
            {t.btnPresets}
          </button>
          <button
            onClick={handleLoadDemo}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-stone-950 hover:bg-amber-400 cursor-pointer shadow-sm shadow-amber-500/20"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {t.btnDemo}
          </button>
        </div>
      </header>

      {/* Main 2-column Studio */}
      <div className="grid flex-1 grid-cols-1 gap-4 p-4 lg:grid-cols-[390px_1fr]">
        {/* LEFT SIDEBAR — Controls */}
        <aside className="flex flex-col gap-3 overflow-y-auto pr-0.5">
          {/* Card 1: Photo & Calibration */}
          <section className="rounded-xl border border-stone-800 bg-stone-900/70 p-3.5">
            <div className="mb-2.5 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-stone-300">
                <Camera className="h-3.5 w-3.5 text-amber-400" />
                {t.sec1Title}
              </h2>
              <div className="flex rounded-md border border-stone-700 bg-stone-950 p-0.5 text-[11px] font-mono">
                {(['A4', 'LETTER'] as PaperType[]).map((p) => (
                  <button
                    key={p}
                    onClick={() => setPaper(p)}
                    className={`rounded px-2 py-0.5 cursor-pointer ${
                      paper === p ? 'bg-amber-500 text-stone-950 font-semibold' : 'text-stone-400 hover:text-stone-200'
                    }`}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFileUpload(f);
              }}
            />
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => fileInputRef.current?.click()}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-dashed border-stone-600 bg-stone-950/60 py-2.5 px-2 text-[11px] font-medium text-stone-200 hover:border-amber-500 hover:text-amber-300 cursor-pointer"
              >
                <Upload className="h-3.5 w-3.5 text-amber-400 shrink-0" />
                <span className="truncate">{t.uploadPrompt}</span>
              </button>
              <button
                onClick={() => setShowCameraModal(true)}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-stone-700 bg-stone-950/70 py-2.5 px-2 text-[11px] font-medium text-stone-200 hover:border-emerald-500/70 hover:text-emerald-300 cursor-pointer"
              >
                <Camera className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                <span className="truncate">{t.btnCamera}</span>
              </button>
            </div>

            {/* Background mode selector (Light paper vs Dark cutting mat for shiny chrome/white tools!) */}
            <div className="mt-2.5 flex items-center justify-between gap-2 text-[11px]">
              <span className="text-stone-400">{t.bgModeLabel}:</span>
              <div className="flex rounded-md border border-stone-800 bg-stone-950 p-0.5 text-[10px]">
                {(
                  [
                    ['auto', t.bgAuto],
                    ['light', t.bgLight],
                    ['dark', t.bgDark],
                  ] as [BgMode, string][]
                ).map(([m, lbl]) => (
                  <button
                    key={m}
                    onClick={() => handleBgModeChange(m)}
                    className={`rounded px-1.5 py-0.5 cursor-pointer ${
                      bgMode === m ? 'bg-stone-800 text-amber-300 font-semibold' : 'text-stone-400 hover:text-stone-200'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {/* 100 mm Printed Bar Scale Calibration */}
            <div className="mt-2.5 rounded-lg border border-stone-800 bg-stone-950/60 p-2.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-stone-200">{t.barScaleTitle}</span>
                {Math.abs(measuredBarMm - 100) >= 0.05 ? (
                  <button
                    onClick={() => handleMeasuredBarChange('100')}
                    className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[10px] text-amber-300 border border-amber-500/40 hover:bg-amber-500/30 cursor-pointer"
                  >
                    {(paperScale * 100).toFixed(1)}% · {t.barReset}
                  </button>
                ) : (
                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300 border border-emerald-500/30">
                    {t.barExact}
                  </span>
                )}
              </div>
              <div className="mt-1.5 flex items-center gap-2">
                <input
                  type="text"
                  inputMode="decimal"
                  aria-label="Medida real de la barra de 100 mm en milímetros"
                  value={measuredBarInput}
                  onChange={(e) => handleMeasuredBarChange(e.target.value)}
                  className="w-24 rounded-md border border-stone-700 bg-stone-900 px-2 py-1 font-mono text-xs text-stone-100 focus:border-amber-500 focus:outline-none"
                />
                <span className="font-mono text-stone-400">mm</span>
                <span className="ml-auto font-mono text-[10px] text-stone-400">
                  Factor ×{paperScale.toFixed(4)}
                </span>
              </div>
              <p className="mt-1.5 text-[10px] leading-relaxed text-stone-400">{t.barHint}</p>
              {workspace?.detectedPaperScale &&
                Math.abs(workspace.detectedPaperScale.barMm - measuredBarMm) >= 0.5 && (
                  <div className="mt-2 flex items-center justify-between gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200">
                    <span>
                      {t.autoScaleDetected}{' '}
                      <strong className="font-mono text-amber-100">
                        {workspace.detectedPaperScale.barMm.toFixed(1)} mm
                      </strong>
                    </span>
                    <button
                      onClick={() => handleMeasuredBarChange(workspace.detectedPaperScale!.barMm.toFixed(1))}
                      className="rounded bg-amber-500 px-2 py-0.5 font-semibold text-stone-950 hover:bg-amber-400 cursor-pointer"
                    >
                      {t.applyBtn}
                    </button>
                  </div>
                )}
            </div>

            {statusMsg && (
              <div className="mt-2 flex items-center justify-between gap-1.5 rounded-md bg-emerald-950/50 border border-emerald-800/60 px-2.5 py-1.5 text-[11px] font-mono text-emerald-300">
                <span className="flex items-center gap-1.5 truncate">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate">{statusMsg}</span>
                </span>
                {workspace && (
                  <button
                    onClick={() => setShowCornerModal(true)}
                    className="flex shrink-0 items-center gap-1 rounded bg-stone-900/90 border border-stone-700 px-1.5 py-0.5 text-[10px] text-amber-300 hover:border-amber-500 cursor-pointer"
                  >
                    <Crop className="h-3 w-3" />
                    {t.adjustCorners}
                  </button>
                )}
              </div>
            )}
            {errorMsg && (
              <div className="mt-2 rounded-md bg-red-950/60 border border-red-800/70 px-2.5 py-1.5 text-[11px] text-red-300">
                {errorMsg}
              </div>
            )}
          </section>

          {/* Card 2: Parallax 3D & Segmentation */}
          <section className="rounded-xl border border-stone-800 bg-stone-900/70 p-3.5">
            <h2 className="mb-3 flex items-center justify-between text-xs font-bold uppercase tracking-wider text-stone-300">
              <span className="flex items-center gap-2">
                <Ruler className="h-3.5 w-3.5 text-amber-400" />
                {t.sec2Title}
              </span>
              {maxParallaxMm > 0.1 && (
                <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                  −{maxParallaxMm.toFixed(1)} mm {t.correctedBadge}
                </span>
              )}
            </h2>

            <div className="space-y-3 text-xs">
              <div>
                <div className="mb-1 flex justify-between">
                  <span className="text-stone-300">{t.toolHeight}</span>
                  <span className="font-mono text-amber-300">{objectHeightMm} mm</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={60}
                  step={1}
                  value={objectHeightMm}
                  onChange={(e) => handleHeightParallaxChange(Number(e.target.value), parallaxRatio)}
                  className="w-full"
                />
                <div className="mt-1 flex gap-1.5 text-[11px]">
                  <button
                    onClick={() => handleHeightParallaxChange(objectHeightMm, 1.0)}
                    className={`flex-1 rounded py-1 border cursor-pointer ${
                      parallaxRatio === 1.0
                        ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                        : 'border-stone-700 bg-stone-950 text-stone-400'
                    }`}
                  >
                    {t.flatEdge}
                  </button>
                  <button
                    onClick={() => handleHeightParallaxChange(objectHeightMm, 0.5)}
                    className={`flex-1 rounded py-1 border cursor-pointer ${
                      parallaxRatio === 0.5
                        ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                        : 'border-stone-700 bg-stone-950 text-stone-400'
                    }`}
                  >
                    {t.cylHandle}
                  </button>
                </div>
              </div>

              {/* 3-Engine Selector: U²-Net 2x Auto vs Interactive SlimSAM Magic-Tap vs Classic */}
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-2.5 space-y-2">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="flex items-center gap-1.5 font-semibold text-emerald-200">
                    <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                    {t.segEngineLabel}
                  </span>
                  <span className="font-mono text-[10px] text-emerald-300/90 truncate">
                    {segEngine === 'sam'
                      ? samState === 'downloading'
                        ? t.samDownloading
                        : samState === 'encoding'
                          ? t.samEncoding
                          : samMs != null
                            ? `SAM ${samMs} ms`
                            : samState === 'ready'
                              ? t.samReady
                              : 'SlimSAM 13.8 MB'
                      : neuralRunning
                        ? t.aiRunning
                        : neuralState === 'loading'
                          ? t.aiLoadingModel
                          : neuralState === 'ready'
                            ? neuralMs != null && segEngine === 'neural'
                              ? `${neuralMs} ms`
                              : t.aiReady
                            : neuralState === 'error'
                              ? t.aiFallback
                              : 'U²-Net 4.4 MB'}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1 text-[11px]">
                  <button
                    onClick={() => handleSegEngineChange('neural')}
                    className={`rounded-md py-1.5 px-1.5 border font-medium cursor-pointer ${
                      segEngine === 'neural'
                        ? 'border-emerald-400/70 bg-emerald-500/20 text-emerald-100'
                        : 'border-stone-800 bg-stone-950 text-stone-400 hover:text-stone-200'
                    }`}
                  >
                    {t.segNeural}
                  </button>
                  <button
                    onClick={() => handleSegEngineChange('sam')}
                    className={`rounded-md py-1.5 px-1.5 border font-medium cursor-pointer ${
                      segEngine === 'sam'
                        ? 'border-violet-400/80 bg-violet-500/25 text-violet-100'
                        : 'border-stone-800 bg-stone-950 text-stone-400 hover:text-stone-200'
                    }`}
                  >
                    {t.segSam}
                  </button>
                  <button
                    onClick={() => handleSegEngineChange('classic')}
                    className={`rounded-md py-1.5 px-1.5 border font-medium cursor-pointer ${
                      segEngine === 'classic'
                        ? 'border-amber-400/70 bg-amber-500/20 text-amber-100'
                        : 'border-stone-800 bg-stone-950 text-stone-400 hover:text-stone-200'
                    }`}
                  >
                    {t.segClassic}
                  </button>
                </div>

                {segEngine === 'neural' && (
                  <label className="flex items-center justify-between gap-2 text-[11px] text-emerald-100/90 cursor-pointer">
                    <span>{t.zoomTtaLabel}</span>
                    <input
                      type="checkbox"
                      checked={neuralRefineZoom}
                      onChange={(e) => handleNeuralRefineZoomToggle(e.target.checked)}
                    />
                  </label>
                )}

                {segEngine === 'sam' && (
                  <div className="space-y-2 rounded-md border border-violet-500/30 bg-violet-950/30 p-2">
                    <div className="grid grid-cols-3 gap-1 text-[11px]">
                      <button
                        disabled={!workspace}
                        onClick={() => setBrushMode(brushMode === 'sam_add' ? 'none' : 'sam_add')}
                        className={`rounded py-1 border font-semibold cursor-pointer disabled:opacity-40 ${
                          brushMode === 'sam_add'
                            ? 'border-emerald-400 bg-emerald-500 text-stone-950'
                            : 'border-emerald-500/40 bg-stone-950 text-emerald-300'
                        }`}
                      >
                        {t.samAddBtn}
                      </button>
                      <button
                        disabled={!workspace}
                        onClick={() => setBrushMode(brushMode === 'sam_remove' ? 'none' : 'sam_remove')}
                        className={`rounded py-1 border font-semibold cursor-pointer disabled:opacity-40 ${
                          brushMode === 'sam_remove'
                            ? 'border-red-400 bg-red-500 text-white'
                            : 'border-red-500/40 bg-stone-950 text-red-300'
                        }`}
                      >
                        {t.samRemoveBtn}
                      </button>
                      <button
                        disabled={!workspace}
                        onClick={handleSamAutoCenter}
                        className="rounded py-1 border border-violet-500/40 bg-stone-950 text-violet-200 hover:bg-violet-900/40 cursor-pointer disabled:opacity-40"
                      >
                        {t.samAutoCenter}
                      </button>
                    </div>
                    <div className="flex items-center justify-between gap-1 text-[10px]">
                      <span className="text-stone-400">{t.samLevelLabel}</span>
                      <div className="flex gap-1">
                        {(['auto', 0, 1, 2] as const).map((lv) => (
                          <button
                            key={String(lv)}
                            disabled={!workspace || samPoints.length === 0}
                            onClick={() => handleSamMaskChoiceChange(lv)}
                            className={`rounded px-1.5 py-0.5 border font-mono cursor-pointer disabled:opacity-40 ${
                              samMaskChoice === lv
                                ? 'border-violet-400 bg-violet-500/30 text-violet-100 font-semibold'
                                : 'border-stone-700 bg-stone-950 text-stone-400'
                            }`}
                          >
                            {lv === 'auto' ? 'Auto' : `N${lv + 1}`}
                            {lv !== 'auto' && samMaskChoice === 'auto' && samSelectedMask === lv ? '•' : ''}
                          </button>
                        ))}
                      </div>
                      <div className="flex gap-1 ml-auto">
                        <button
                          disabled={samPoints.length === 0}
                          onClick={handleSamUndo}
                          className="rounded border border-stone-700 bg-stone-950 px-1.5 py-0.5 text-stone-300 hover:text-white cursor-pointer disabled:opacity-40"
                        >
                          {t.samUndo}
                        </button>
                        <button
                          disabled={samPoints.length === 0}
                          onClick={handleSamClear}
                          className="rounded border border-stone-700 bg-stone-950 px-1.5 py-0.5 text-stone-300 hover:text-white cursor-pointer disabled:opacity-40"
                        >
                          {t.samClear}
                        </button>
                      </div>
                    </div>
                    {samMaskStats.length === 3 && (
                      <div className="font-mono text-[9px] text-violet-200/80">
                        N1:{samMaskStats[0].areaPct.toFixed(0)}% · N2:{samMaskStats[1].areaPct.toFixed(0)}% · N3:{samMaskStats[2].areaPct.toFixed(0)}%
                      </div>
                    )}
                    <p className="text-[10px] text-violet-200/80 leading-snug">{t.samHint}</p>
                  </div>
                )}

                {segEngine === 'classic' && (
                  <>
                    <div>
                      <div className="mb-1 flex justify-between text-[11px]">
                        <span className="font-medium text-sky-200">{t.shadowFilter}</span>
                        <span className="font-mono text-sky-300">{shadowRejection}%</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        step={5}
                        value={shadowRejection}
                        onChange={(e) => handleShadowRejectionChange(Number(e.target.value))}
                        className="w-full"
                      />
                    </div>
                    <label className="flex items-center justify-between gap-2 text-[11px] text-stone-200 cursor-pointer">
                      <span>{t.edgeAssistLabel}</span>
                      <input
                        type="checkbox"
                        checked={edgeAssist}
                        onChange={(e) => handleEdgeAssistChange(e.target.checked)}
                      />
                    </label>
                  </>
                )}

                <div className="flex items-center gap-1.5">
                  <button
                    disabled={!workspace}
                    onClick={() => {
                      if (activeView === '3d' || activeView === 'layout') setActiveView('split');
                      setBrushMode(brushMode === 'sample_shadow' ? 'none' : 'sample_shadow');
                    }}
                    className={`flex flex-1 items-center justify-center gap-1.5 rounded-md border py-1.5 text-[11px] font-medium cursor-pointer disabled:opacity-40 ${
                      brushMode === 'sample_shadow'
                        ? 'border-sky-400 bg-sky-500 text-stone-950 font-semibold'
                        : 'border-sky-500/40 bg-stone-950 text-sky-200 hover:bg-sky-950/60'
                    }`}
                  >
                    <Pipette className="h-3.5 w-3.5" />
                    {t.sampleShadowBtn}
                    {workspace && workspace.shadowSamples.length > 0 ? ` (${workspace.shadowSamples.length})` : ''}
                  </button>
                  {workspace && workspace.shadowSamples.length > 0 && (
                    <button
                      onClick={handleClearShadowSamples}
                      className="rounded-md border border-stone-700 bg-stone-950 px-2 py-1.5 text-[10px] text-stone-300 hover:text-stone-100 cursor-pointer"
                    >
                      {t.clearShadowSamples}
                    </button>
                  )}
                </div>
                <p className="text-[10px] text-stone-400">{t.shadowTip}</p>
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span className="text-stone-300">{t.shadowThresh}</span>
                  <span className="font-mono text-stone-300">{threshold}</span>
                </div>
                <input
                  type="range"
                  min={22}
                  max={235}
                  value={threshold}
                  disabled={!workspace}
                  onChange={(e) => handleThresholdChange(Number(e.target.value))}
                  className="w-full disabled:opacity-40"
                />
              </div>

              {/* Contour Smoothing & Geometric Primitive Snap */}
              <div>
                <div className="mb-1 text-[11px] text-stone-400">{t.contourRefinement}:</div>
                <div className="grid grid-cols-5 gap-1 text-[10px]">
                  {(
                    [
                      ['free', t.cFree],
                      ['smooth', t.cSmooth],
                      ['rect', t.cRect],
                      ['circle', t.cCircle],
                      ['capsule', t.cCapsule],
                    ] as [ContourSnapMode, string][]
                  ).map(([cm, lbl]) => (
                    <button
                      key={cm}
                      onClick={() => handleContourModeChange(cm)}
                      disabled={!workspace}
                      className={`rounded py-1 border cursor-pointer disabled:opacity-40 ${
                        contourMode === cm
                          ? 'border-amber-500/60 bg-amber-500/15 text-amber-200 font-semibold'
                          : 'border-stone-800 bg-stone-950 text-stone-400 hover:text-stone-200'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              {/* Interactive Mask Paint/Erase Brush */}
              <div className="flex items-center justify-between gap-1.5 pt-0.5">
                <span className="text-[11px] text-stone-400">{t.manualRetouch}</span>
                <div className="flex gap-1">
                  <button
                    onClick={() => setBrushMode(brushMode === 'add' ? 'none' : 'add')}
                    className={`flex items-center gap-1 rounded px-2 py-1 text-[11px] border cursor-pointer ${
                      brushMode === 'add'
                        ? 'border-amber-400 bg-amber-500 text-stone-950 font-semibold'
                        : 'border-stone-700 bg-stone-950 text-stone-300'
                    }`}
                  >
                    <Brush className="h-3 w-3" /> {t.brushAdd}
                  </button>
                  <button
                    onClick={() => setBrushMode(brushMode === 'erase' ? 'none' : 'erase')}
                    className={`flex items-center gap-1 rounded px-2 py-1 text-[11px] border cursor-pointer ${
                      brushMode === 'erase'
                        ? 'border-red-400 bg-red-500 text-white font-semibold'
                        : 'border-stone-700 bg-stone-950 text-stone-300'
                    }`}
                  >
                    <Eraser className="h-3 w-3" /> {t.brushErase}
                  </button>
                </div>
              </div>
              {brushMode !== 'none' &&
                brushMode !== 'sample_shadow' &&
                brushMode !== 'sam_add' &&
                brushMode !== 'sam_remove' && (
                <div className="flex items-center gap-2 text-[11px] text-stone-400">
                  <span>{t.brushRadius}</span>
                  <input
                    type="range"
                    min={1.5}
                    max={14}
                    step={0.5}
                    value={brushRadiusMm}
                    onChange={(e) => setBrushRadiusMm(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="font-mono text-stone-200">{brushRadiusMm} mm</span>
                </div>
              )}
            </div>
          </section>

          {/* Card 3: CAD & Gridfinity Settings */}
          <section className="rounded-xl border border-stone-800 bg-stone-900/70 p-3.5">
            <h2 className="mb-3 flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-stone-300">
              <Box className="h-3.5 w-3.5 text-amber-400" />
              {t.sec3Title}
            </h2>

            {/* Mode selector */}
            <div className="mb-3 grid grid-cols-3 gap-1 rounded-lg bg-stone-950 p-1 text-[11px] font-medium border border-stone-800">
              {(
                [
                  ['gridfinity', t.modeGf],
                  ['flat_tray', t.modeTray],
                  ['fit_test_ring', t.modeRing],
                ] as [BinMode, string][]
              ).map(([m, label]) => (
                <button
                  key={m}
                  onClick={() => setBinCfg((c) => ({ ...c, mode: m }))}
                  className={`rounded-md py-1.5 cursor-pointer transition ${
                    binCfg.mode === m ? 'bg-amber-500 text-stone-950 font-semibold' : 'text-stone-400 hover:text-stone-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="space-y-3 text-xs">
              <div>
                <div className="mb-1 flex justify-between">
                  <span className="text-stone-300">{t.clearance}</span>
                  <span className="font-mono text-amber-300">+{binCfg.clearanceMm.toFixed(1)} mm</span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={2.0}
                  step={0.1}
                  value={binCfg.clearanceMm}
                  onChange={(e) => setBinCfg((c) => ({ ...c, clearanceMm: Number(e.target.value) }))}
                  className="w-full"
                />
              </div>

              {binCfg.mode !== 'fit_test_ring' && (
                <>
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span className="text-stone-300">{t.cavityDepth}</span>
                      <span className="font-mono text-stone-200">{binCfg.cavityDepthMm} mm</span>
                    </div>
                    <input
                      type="range"
                      min={4}
                      max={45}
                      step={1}
                      value={binCfg.cavityDepthMm}
                      onChange={(e) => setBinCfg((c) => ({ ...c, cavityDepthMm: Number(e.target.value) }))}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span className="text-stone-300">{t.topChamfer}</span>
                      <span className="font-mono text-stone-200">{binCfg.chamferMm.toFixed(1)} mm</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={2.4}
                      step={0.2}
                      value={binCfg.chamferMm}
                      onChange={(e) => setBinCfg((c) => ({ ...c, chamferMm: Number(e.target.value) }))}
                      className="w-full"
                    />
                  </div>
                </>
              )}

              {binCfg.mode === 'gridfinity' && (
                <div className="space-y-2 rounded-lg border border-stone-800 bg-stone-950/60 p-2.5">
                  <label className="flex items-center justify-between text-[11px]">
                    <span className="text-stone-300">{t.autoGrid}</span>
                    <input
                      type="checkbox"
                      checked={binCfg.autoGrid}
                      onChange={(e) => setBinCfg((c) => ({ ...c, autoGrid: e.target.checked }))}
                    />
                  </label>
                  {!binCfg.autoGrid && (
                    <div className="grid grid-cols-2 gap-2 pt-1">
                      <label className="text-[11px] text-stone-400">
                        {t.unitsX}
                        <input
                          type="number"
                          min={1}
                          max={8}
                          value={binCfg.gridX}
                          onChange={(e) => setBinCfg((c) => ({ ...c, gridX: Math.max(1, Number(e.target.value)) }))}
                          className="mt-0.5 w-full rounded border border-stone-700 bg-stone-900 px-2 py-1 font-mono text-stone-100"
                        />
                      </label>
                      <label className="text-[11px] text-stone-400">
                        {t.unitsY}
                        <input
                          type="number"
                          min={1}
                          max={8}
                          value={binCfg.gridY}
                          onChange={(e) => setBinCfg((c) => ({ ...c, gridY: Math.max(1, Number(e.target.value)) }))}
                          className="mt-0.5 w-full rounded border border-stone-700 bg-stone-900 px-2 py-1 font-mono text-stone-100"
                        />
                      </label>
                    </div>
                  )}
                  <div className="flex items-center justify-between pt-1">
                    <span className="text-[11px] text-stone-300">{t.minHeight}</span>
                    <span className="font-mono text-stone-200">{binCfg.heightUnits}u ({binCfg.heightUnits * 7} mm)</span>
                  </div>
                  <input
                    type="range"
                    min={2}
                    max={9}
                    step={1}
                    value={binCfg.heightUnits}
                    onChange={(e) => setBinCfg((c) => ({ ...c, heightUnits: Number(e.target.value) }))}
                    className="w-full"
                  />
                </div>
              )}

              {/* Feature Toggles */}
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <label className="flex items-center gap-2 rounded border border-stone-800 bg-stone-950/60 px-2.5 py-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={binCfg.fingerNotches}
                    onChange={(e) => setBinCfg((c) => ({ ...c, fingerNotches: e.target.checked }))}
                  />
                  <span>{t.fingerNotches}</span>
                </label>
                <label className="flex items-center gap-2 rounded border border-stone-800 bg-stone-950/60 px-2.5 py-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={binCfg.keepIslands}
                    onChange={(e) => setBinCfg((c) => ({ ...c, keepIslands: e.target.checked }))}
                  />
                  <span>
                    {t.keepIslands}
                    {plateTools.some((pt) => pt.holePolygonsMm && pt.holePolygonsMm.length > 0)
                      ? ` (${plateTools.reduce((a, pt) => a + (pt.holePolygonsMm?.length ?? 0), 0)})`
                      : ''}
                  </span>
                </label>
                {binCfg.mode === 'gridfinity' && (
                  <>
                    <label className="flex items-center gap-2 rounded border border-stone-800 bg-stone-950/60 px-2.5 py-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={binCfg.magnets}
                        onChange={(e) => setBinCfg((c) => ({ ...c, magnets: e.target.checked }))}
                      />
                      <Magnet className="h-3 w-3 text-stone-400" />
                      <span>{t.magnets}</span>
                    </label>
                    <label className="flex items-center gap-2 rounded border border-stone-800 bg-stone-950/60 px-2.5 py-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={binCfg.stackingLip}
                        onChange={(e) => setBinCfg((c) => ({ ...c, stackingLip: e.target.checked }))}
                      />
                      <span>{t.stackingLip}</span>
                    </label>
                    <label className="flex items-center gap-2 rounded border border-stone-800 bg-stone-950/60 px-2.5 py-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={binCfg.screws}
                        onChange={(e) => setBinCfg((c) => ({ ...c, screws: e.target.checked }))}
                      />
                      <span>{t.screws}</span>
                    </label>
                  </>
                )}
              </div>

              {binCfg.mode !== 'fit_test_ring' && (
                <label className="flex items-center justify-between gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/5 px-2.5 py-2 text-[11px] text-emerald-200 cursor-pointer">
                  <span className="flex items-center gap-1.5">
                    <Package className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                    {t.bonusPocket}
                  </span>
                  <input
                    type="checkbox"
                    checked={binCfg.bonusPocket}
                    onChange={(e) => setBinCfg((c) => ({ ...c, bonusPocket: e.target.checked }))}
                  />
                </label>
              )}

              {/* Multicolor Shadowboard + Labels + Auto-Split */}
              {binCfg.mode !== 'fit_test_ring' && (
                <div className="space-y-2 rounded-lg border border-amber-500/25 bg-amber-500/5 p-2.5">
                  <label className="flex items-center justify-between text-[11px] font-medium text-amber-200 cursor-pointer">
                    <span className="flex items-center gap-1.5">
                      <Layers className="h-3.5 w-3.5 text-amber-400" />
                      {t.shadowboard}
                    </span>
                    <input
                      type="checkbox"
                      checked={binCfg.shadowboardInlay}
                      onChange={(e) => setBinCfg((c) => ({ ...c, shadowboardInlay: e.target.checked }))}
                    />
                  </label>
                  {binCfg.shadowboardInlay && (
                    <div className="flex items-center gap-3 pt-1 text-[11px]">
                      <label className="flex items-center gap-1.5 text-stone-300">
                        {t.colorBody}
                        <input
                          type="color"
                          value={binCfg.bodyColor}
                          onChange={(e) => setBinCfg((c) => ({ ...c, bodyColor: e.target.value }))}
                          className="h-5 w-7 cursor-pointer rounded border-0 bg-transparent"
                        />
                      </label>
                      <label className="flex items-center gap-1.5 text-stone-300">
                        {t.colorFloor}
                        <input
                          type="color"
                          value={binCfg.inlayColor}
                          onChange={(e) => setBinCfg((c) => ({ ...c, inlayColor: e.target.value }))}
                          className="h-5 w-7 cursor-pointer rounded border-0 bg-transparent"
                        />
                      </label>
                    </div>
                  )}

                  {/* Multicolor / Engraved Tool Label */}
                  <div className="space-y-2 border-t border-stone-800 pt-2">
                    <label className="flex items-center justify-between text-[11px] font-medium text-stone-200">
                      <span className="flex items-center gap-1.5">
                        <Type className="h-3.5 w-3.5 text-amber-400" />
                        {t.labelHeader}
                      </span>
                      {binCfg.labelText.trim() && (
                        <button
                          onClick={() => setBinCfg((c) => ({ ...c, labelText: '' }))}
                          className="text-[10px] text-stone-400 hover:text-stone-200 cursor-pointer"
                        >
                          {t.labelRemove}
                        </button>
                      )}
                    </label>
                    <input
                      type="text"
                      maxLength={24}
                      placeholder={t.labelPlaceholder}
                      value={binCfg.labelText}
                      onChange={(e) => setBinCfg((c) => ({ ...c, labelText: e.target.value }))}
                      className="w-full rounded-md border border-stone-700 bg-stone-950 px-2.5 py-1.5 font-mono text-xs text-stone-100 placeholder:text-stone-600 focus:border-amber-500 focus:outline-none"
                    />
                    {hasAnyLabelText && (
                      <div className="space-y-2">
                        {/* Label Position: Front Rim / Inside Cavity / Back Rim */}
                        <div className="grid grid-cols-3 gap-1 text-[10px]">
                          {(
                            [
                              ['front_rim', t.posFront],
                              ['inside_cavity', t.posInside],
                              ['back_rim', t.posBack],
                            ] as [LabelPosition, string][]
                          ).map(([pos, lbl]) => (
                            <button
                              key={pos}
                              onClick={() => setBinCfg((c) => ({ ...c, labelPosition: pos }))}
                              className={`rounded py-1 border cursor-pointer ${
                                binCfg.labelPosition === pos
                                  ? 'border-amber-500/60 bg-amber-500/15 text-amber-200 font-semibold'
                                  : 'border-stone-800 bg-stone-950 text-stone-400'
                              }`}
                            >
                              {lbl}
                            </button>
                          ))}
                        </div>

                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <label className="flex items-center gap-1.5 text-stone-200 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={binCfg.labelMulticolor}
                              onChange={(e) => setBinCfg((c) => ({ ...c, labelMulticolor: e.target.checked }))}
                            />
                            <span>{t.labelMulti}</span>
                          </label>
                          {binCfg.labelMulticolor && (
                            <div className="flex items-center gap-1.5">
                              <span className="rounded bg-stone-900 px-1.5 py-0.5 font-mono text-[10px] text-amber-300 border border-stone-700">
                                Ext {labelUsesThird ? '3' : '2'}
                              </span>
                              <input
                                type="color"
                                value={binCfg.labelColor}
                                onChange={(e) => setBinCfg((c) => ({ ...c, labelColor: e.target.value }))}
                                className="h-5 w-7 cursor-pointer rounded border-0 bg-transparent"
                              />
                            </div>
                          )}
                        </div>
                        <div className="flex items-center justify-between text-[11px] text-stone-400">
                          <span>{t.labelSize}</span>
                          <span className="font-mono text-stone-200">{binCfg.labelSizeMm.toFixed(1)} mm</span>
                        </div>
                        <input
                          type="range"
                          min={4.5}
                          max={12}
                          step={0.5}
                          value={binCfg.labelSizeMm}
                          onChange={(e) => setBinCfg((c) => ({ ...c, labelSizeMm: Number(e.target.value) }))}
                          className="w-full"
                        />
                        {binCfg.labelPosition !== 'inside_cavity' && (
                          <div className="flex gap-1.5 text-[11px]">
                            <button
                              onClick={() => setBinCfg((c) => ({ ...c, labelStyle: 'flush' }))}
                              className={`flex-1 rounded py-1 border cursor-pointer ${
                                binCfg.labelStyle === 'flush'
                                  ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                                  : 'border-stone-700 bg-stone-950 text-stone-400'
                              }`}
                            >
                              {binCfg.labelMulticolor ? t.labelFlush : t.labelEngraved}
                            </button>
                            <button
                              onClick={() => setBinCfg((c) => ({ ...c, labelStyle: 'raised' }))}
                              className={`flex-1 rounded py-1 border cursor-pointer ${
                                binCfg.labelStyle === 'raised'
                                  ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                                  : 'border-stone-700 bg-stone-950 text-stone-400'
                              }`}
                            >
                              {t.labelRaised}
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="flex items-center justify-between border-t border-stone-800 pt-2 text-[11px]">
                    <span className="text-stone-400">{t.bedSplit}</span>
                    <select
                      value={binCfg.printerBedMm}
                      onChange={(e) => setBinCfg((c) => ({ ...c, printerBedMm: Number(e.target.value) as 180 | 220 | 256 }))}
                      className="rounded border border-stone-700 bg-stone-900 px-1.5 py-0.5 font-mono text-stone-200"
                    >
                      <option value={180}>180 mm (A1 mini)</option>
                      <option value={220}>220 mm (AD5X / V3 SE)</option>
                      <option value={256}>256 mm (P1S / X1C)</option>
                    </select>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Card 4: Multi-Tool Plate, Per-Tool Depth/Label & JSON Library */}
          <section className="rounded-xl border border-stone-800 bg-stone-900/70 p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="text-xs font-bold uppercase tracking-wider text-stone-300">
                {t.sec4Title} ({plateTools.length})
              </h2>
              {plateTools.length > 0 && (
                <button
                  onClick={handleAutoPack}
                  className="flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-200 hover:bg-amber-500/25 cursor-pointer"
                >
                  <LayoutGrid className="h-3 w-3" />
                  {t.autoPack}
                </button>
              )}
            </div>
            {plateTools.length === 0 ? (
              <p className="text-[11px] text-stone-500">{t.emptyTools}</p>
            ) : (
              <div className="space-y-2">
                {plateTools.map((pt) => (
                  <div
                    key={pt.id}
                    className="flex flex-col gap-1.5 rounded-lg border border-stone-800 bg-stone-950/70 p-2 text-[11px]"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-stone-200">{pt.name}</span>
                      <span className="font-mono text-stone-400">
                        {pt.widthMm.toFixed(1)}×{pt.heightMm.toFixed(1)} mm
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        onClick={() =>
                          setPlateTools((prev) =>
                            prev.map((x) => (x.id === pt.id ? { ...x, rotationDeg: (x.rotationDeg + 45) % 360 } : x))
                          )
                        }
                        className="flex items-center gap-1 rounded border border-stone-700 px-1.5 py-0.5 text-stone-300 hover:bg-stone-800 cursor-pointer"
                      >
                        <RotateCw className="h-3 w-3" /> {pt.rotationDeg}°
                      </button>
                      <button
                        onClick={() =>
                          setPlateTools((prev) =>
                            prev.map((x) => (x.id === pt.id ? { ...x, mirrorX: !x.mirrorX } : x))
                          )
                        }
                        className={`flex items-center gap-1 rounded border px-1.5 py-0.5 cursor-pointer ${
                          pt.mirrorX ? 'border-amber-500/60 text-amber-200 bg-amber-500/15' : 'border-stone-700 text-stone-300'
                        }`}
                        title={t.mirrorBtn}
                      >
                        <FlipHorizontal className="h-3 w-3" />
                      </button>
                      <label className="flex items-center gap-1 text-[10px] text-stone-400">
                        {t.depthShort}:
                        <input
                          type="number"
                          min={4}
                          max={45}
                          placeholder={String(binCfg.cavityDepthMm)}
                          value={pt.customDepthMm ?? ''}
                          onChange={(e) => {
                            const v = e.target.value ? Number(e.target.value) : null;
                            setPlateTools((prev) => prev.map((x) => (x.id === pt.id ? { ...x, customDepthMm: v } : x)));
                          }}
                          className="w-11 rounded border border-stone-700 bg-stone-900 px-1 py-0.5 font-mono text-[10px] text-stone-100"
                        />
                      </label>
                      <input
                        type="text"
                        maxLength={12}
                        placeholder={`${t.labelShort}...`}
                        value={pt.toolLabel ?? ''}
                        onChange={(e) =>
                          setPlateTools((prev) =>
                            prev.map((x) => (x.id === pt.id ? { ...x, toolLabel: e.target.value } : x))
                          )
                        }
                        className="w-16 rounded border border-stone-700 bg-stone-900 px-1.5 py-0.5 font-mono text-[10px] text-amber-200 placeholder:text-stone-600"
                        title={lang === 'es' ? 'Etiqueta individual dentro de este hueco' : 'Per-tool inside-cavity label'}
                      />
                      <button
                        onClick={() => handleSaveToLibrary(pt)}
                        className="rounded border border-stone-700 px-1.5 py-0.5 text-[10px] text-amber-300 hover:bg-stone-800 cursor-pointer"
                      >
                        {t.saveBtn}
                      </button>
                      <button
                        onClick={() => setPlateTools((prev) => prev.filter((x) => x.id !== pt.id))}
                        className="ml-auto rounded p-0.5 text-stone-500 hover:text-red-400 cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Local Library + Portable JSON Backup */}
            <div className="mt-3 border-t border-stone-800 pt-2.5">
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="text-[10px] font-bold uppercase tracking-wider text-stone-400">
                  {t.myLibrary} ({library.length})
                </span>
                <div className="flex gap-1">
                  <button
                    onClick={handleExportProjectJson}
                    className="flex items-center gap-1 rounded border border-stone-700 bg-stone-950 px-1.5 py-0.5 text-[10px] text-stone-300 hover:border-amber-500 cursor-pointer"
                  >
                    <FileJson className="h-3 w-3 text-amber-400" />
                    {t.exportJson}
                  </button>
                  <button
                    onClick={() => jsonImportRef.current?.click()}
                    className="rounded border border-stone-700 bg-stone-950 px-1.5 py-0.5 text-[10px] text-stone-300 hover:border-sky-500 cursor-pointer"
                  >
                    {t.importJson}
                  </button>
                  <input
                    ref={jsonImportRef}
                    type="file"
                    accept=".json"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleImportProjectJson(f);
                    }}
                  />
                </div>
              </div>
              {library.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {library.map((lt) => (
                    <button
                      key={lt.id}
                      onClick={() => handleAddToolToPlate(lt)}
                      className="flex items-center gap-1 rounded-md border border-stone-700 bg-stone-950 px-2 py-1 text-[11px] text-stone-300 hover:border-amber-500 hover:text-amber-300 cursor-pointer"
                    >
                      <Plus className="h-3 w-3" />
                      {lt.name}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* Card 5: Full Drawer Planner (IKEA Alex / Malm / Custom Spacers!) */}
          <section className="rounded-xl border border-stone-800 bg-stone-900/70 p-3.5">
            <button
              onClick={() => setDrawerOpen((v) => !v)}
              className="flex w-full items-center justify-between text-xs font-bold uppercase tracking-wider text-stone-300 cursor-pointer"
            >
              <span className="flex items-center gap-2">
                <Grid3X3 className="h-3.5 w-3.5 text-sky-400" />
                {t.drawerTitle}
              </span>
              {drawerOpen ? <ChevronUp className="h-4 w-4 text-stone-400" /> : <ChevronDown className="h-4 w-4 text-stone-400" />}
            </button>

            {drawerOpen && (
              <div className="mt-3 space-y-2.5 text-[11px]">
                <select
                  value={drawerPresetId}
                  onChange={(e) => {
                    const id = e.target.value;
                    setDrawerPresetId(id);
                    const found = DRAWER_PRESETS.find((d) => d.id === id);
                    if (found && id !== 'custom') {
                      setDrawerW(found.widthMm);
                      setDrawerD(found.depthMm);
                    }
                  }}
                  className="w-full rounded-md border border-stone-700 bg-stone-950 px-2 py-1.5 text-stone-200"
                >
                  {DRAWER_PRESETS.map((dp) => (
                    <option key={dp.id} value={dp.id}>
                      {dp.name} ({dp.widthMm}×{dp.depthMm} mm)
                    </option>
                  ))}
                </select>
                <div className="grid grid-cols-2 gap-2">
                  <label className="text-stone-400">
                    {t.drawerWidth}
                    <input
                      type="number"
                      min={84}
                      max={1500}
                      value={drawerW}
                      onChange={(e) => { setDrawerPresetId('custom'); setDrawerW(Number(e.target.value)); }}
                      className="mt-0.5 w-full rounded border border-stone-700 bg-stone-950 px-2 py-1 font-mono text-stone-100"
                    />
                  </label>
                  <label className="text-stone-400">
                    {t.drawerDepth}
                    <input
                      type="number"
                      min={84}
                      max={1500}
                      value={drawerD}
                      onChange={(e) => { setDrawerPresetId('custom'); setDrawerD(Number(e.target.value)); }}
                      className="mt-0.5 w-full rounded border border-stone-700 bg-stone-950 px-2 py-1 font-mono text-stone-100"
                    />
                  </label>
                </div>
                <div className="flex items-center justify-between rounded-md bg-stone-950/80 border border-stone-800 px-2.5 py-2 font-mono text-[11px]">
                  <span className="text-amber-300 font-semibold">
                    {t.drawerCapacity} {drawerGx}×{drawerGy} ({drawerGx * drawerGy}u)
                  </span>
                  <span className="text-stone-400">
                    {t.drawerGap} {drawerGapX.toFixed(0)}×{drawerGapY.toFixed(0)} mm
                  </span>
                </div>
                <button
                  onClick={handleDrawerSpacersDownload}
                  className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 py-1.5 text-xs font-semibold text-sky-200 hover:bg-sky-500/25 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  {t.dlSpacers}
                </button>
              </div>
            )}
          </section>
        </aside>

        {/* RIGHT MAIN WORKSPACE — 2D Photo / 2D Plate Layout / 3D CAD + Export Bar */}
        <main className="flex min-h-[600px] flex-col gap-3">
          {/* View Tabs + Export Actions */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-stone-800 bg-stone-900/70 px-3 py-2">
            <div className="flex flex-wrap rounded-lg bg-stone-950 p-0.5 text-xs border border-stone-800">
              {(
                [
                  ['split', t.tabSplit],
                  ['2d', t.tab2d],
                  ['layout', t.tabLayout],
                  ['3d', t.tab3d],
                ] as const
              ).map(([v, label]) => (
                <button
                  key={v}
                  onClick={() => setActiveView(v)}
                  className={`rounded-md px-2.5 py-1 cursor-pointer ${
                    activeView === v ? 'bg-stone-800 text-stone-100 font-medium' : 'text-stone-400 hover:text-stone-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* Export Buttons */}
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                disabled={!cad}
                onClick={() => cad && triggerDownload(buildBinaryStlBlob(cad.mainParts), `GridSnap_${binCfg.mode}.stl`)}
                className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-stone-950 hover:bg-amber-400 disabled:opacity-40 cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" />
                STL
              </button>
              <button
                disabled={!cad}
                onClick={() => {
                  if (!cad) return;
                  const suffix = activeColorCount > 1 ? `_${activeColorCount}Color` : '';
                  triggerDownload(
                    buildMulticolor3mfBlob(cad, `GridSnap_${binCfg.mode}`, labelUsesThird),
                    `GridSnap_${binCfg.mode}${suffix}.3mf`
                  );
                }}
                className="flex items-center gap-1.5 rounded-lg border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500/25 disabled:opacity-40 cursor-pointer"
              >
                <Layers className="h-3.5 w-3.5" />
                {activeColorCount > 1 ? `3MF ${activeColorCount} ${lang === 'es' ? 'Colores' : 'Colors'}` : '3MF'}
              </button>
              {binCfg.mode === 'gridfinity' && (
                <button
                  disabled={!cad}
                  onClick={handleBaseplateDownload}
                  className="flex items-center gap-1 rounded-lg border border-stone-700 bg-stone-950 px-2.5 py-1.5 text-xs text-stone-200 hover:border-amber-500/60 disabled:opacity-40 cursor-pointer"
                  title={lang === 'es' ? 'Generar base Gridfinity exacta para esta caja' : 'Generate exact matching Gridfinity baseplate'}
                >
                  <Grid3X3 className="h-3.5 w-3.5 text-amber-400" />
                  {t.dlBaseplate} {cad?.stats.gridUnits ? `${cad.stats.gridUnits[0]}×${cad.stats.gridUnits[1]}` : ''}
                </button>
              )}
              <button
                disabled={!plateTools.length}
                onClick={handleQuickFitRingDownload}
                className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-950 px-2.5 py-1.5 text-xs text-stone-200 hover:border-stone-500 disabled:opacity-40 cursor-pointer"
              >
                {t.btnFitRing}
              </button>
              <button
                disabled={!plateTools.length}
                onClick={() => triggerDownload(buildSvg1to1Blob(plateTools), 'GridSnap_Cutout_1to1.svg')}
                className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-950 px-2.5 py-1.5 text-xs text-stone-200 hover:border-stone-500 disabled:opacity-40 cursor-pointer"
              >
                <Scissors className="h-3.5 w-3.5 text-sky-400" />
                {t.btnSvg}
              </button>
            </div>
          </div>

          {/* Interactive 2D / Layout / 3D Canvases */}
          <div
            className={`grid flex-1 gap-3 ${
              activeView === 'split' ? 'grid-cols-1 xl:grid-cols-2' : 'grid-cols-1'
            }`}
          >
            {activeView === 'split' && (
              <div className="min-h-[440px]">
                {workspace ? (
                  <ContourEditor2D
                    workspace={workspace}
                    tools={scannedTools}
                    brushMode={brushMode}
                    brushRadiusMm={brushRadiusMm}
                    showFingerNotches={binCfg.fingerNotches}
                    showIslands={binCfg.keepIslands}
                    samPoints={segEngine === 'sam' ? samPoints : []}
                    paperScale={paperScale}
                    lang={lang}
                    onMaskStrokeEnd={handleMaskStrokeEnd}
                    onPickShadowPixel={handlePickShadowPixel}
                    onSamPoint={handleSamPointAdd}
                  />
                ) : (
                  <PlateLayoutEditor2D
                    tools={plateTools}
                    lang={lang}
                    gridUnits={cad?.stats.gridUnits}
                    showFingerNotches={binCfg.fingerNotches}
                    onChangeTools={setPlateTools}
                    onAutoPack={handleAutoPack}
                  />
                )}
              </div>
            )}
            {activeView === '2d' && (
              <div className="min-h-[480px]">
                <ContourEditor2D
                  workspace={workspace}
                  tools={scannedTools}
                  brushMode={brushMode}
                  brushRadiusMm={brushRadiusMm}
                  showFingerNotches={binCfg.fingerNotches}
                  paperScale={paperScale}
                  lang={lang}
                  onMaskStrokeEnd={handleMaskStrokeEnd}
                  onPickShadowPixel={handlePickShadowPixel}
                />
              </div>
            )}
            {activeView === 'layout' && (
              <div className="min-h-[480px]">
                <PlateLayoutEditor2D
                  tools={plateTools}
                  lang={lang}
                  gridUnits={cad?.stats.gridUnits}
                  showFingerNotches={binCfg.fingerNotches}
                  onChangeTools={setPlateTools}
                  onAutoPack={handleAutoPack}
                />
              </div>
            )}
            {(activeView === 'split' || activeView === '3d') && (
              <div className="min-h-[440px]">
                <Viewport3D
                  cad={cad}
                  bodyColor={binCfg.bodyColor}
                  inlayColor={binCfg.inlayColor}
                  labelColor={binCfg.labelColor}
                  loading={cadLoading}
                  lang={lang}
                />
              </div>
            )}
          </div>
        </main>
      </div>

      {/* Live AR Camera Modal */}
      {showCameraModal && (
        <LiveCameraModal
          lang={lang}
          onCaptureCanvas={(c) => {
            setShowCameraModal(false);
            // Let React paint the closed camera modal immediately before running full-res calibration!
            window.requestAnimationFrame(() => {
              window.setTimeout(() => {
                runCalibrationOnCanvas(c, objectHeightMm, undefined, undefined, true);
              }, 0);
            });
          }}
          onFallbackFile={(f) => {
            setShowCameraModal(false);
            handleFileUpload(f);
          }}
          onClose={() => setShowCameraModal(false)}
        />
      )}

      {/* Manual 4-Corner Paper Calibration Modal */}
      {showCornerModal && workspace && (
        <ManualCornerModal
          sourceCanvas={workspace.sourceCanvas}
          initialCorners={workspace.manualCornersPx}
          lang={lang}
          onApply={(corners) => {
            setShowCornerModal(false);
            runCalibrationOnCanvas(workspace.sourceCanvas, objectHeightMm, undefined, corners, false);
          }}
          onClose={() => setShowCornerModal(false)}
        />
      )}

      {/* Starter Tool Presets Modal */}
      {showPresetModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xs">
          <div className="w-full max-w-lg rounded-2xl border border-stone-700 bg-stone-900 p-4 shadow-2xl">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-bold text-stone-100">{t.presetModalTitle}</h3>
                <p className="text-[11px] text-stone-400">{t.presetModalDesc}</p>
              </div>
              <button onClick={() => setShowPresetModal(false)} className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-800 cursor-pointer">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {STARTER_PRESETS.map((pr) => (
                <button
                  key={pr.id}
                  onClick={() => {
                    handleAddToolToPlate(pr.build());
                    setShowPresetModal(false);
                  }}
                  className="flex flex-col items-start rounded-xl border border-stone-800 bg-stone-950/70 p-3 text-left hover:border-amber-500/60 hover:bg-stone-900 cursor-pointer"
                >
                  <span className="text-xs font-semibold text-stone-100">
                    {lang === 'es' ? pr.nameEs : pr.nameEn}
                  </span>
                  <span className="mt-0.5 font-mono text-[10px] text-amber-400">{pr.desc}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
