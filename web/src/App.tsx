import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Brush,
  Camera,
  CheckCircle2,
  Download,
  Eraser,
  FileDown,
  Github,
  Grid3X3,
  Layers,
  Magnet,
  Plus,
  RotateCw,
  Ruler,
  Scissors,
  Sparkles,
  Trash2,
  Type,
  Upload,
} from 'lucide-react';
import { BinConfig, BinMode, BuiltCadResult, PaperType, ToolTrace } from './lib/types';
import { generateSyntheticDemoCanvas } from './lib/aruco';
import {
  calibrateAndRectifyPhoto,
  extractToolsFromWorkspace,
  recomputeToolParallax,
  RectifiedWorkspace,
  thresholdAndCleanMask,
} from './lib/vision';
import {
  buildBinaryStlBlob,
  buildCadInBrowser,
  buildMulticolor3mfBlob,
  buildSvg1to1Blob,
} from './lib/cadEngine';
import { downloadCalibrationPdf, GRIDSNAP_GITHUB_URL } from './lib/pdfSheet';
import { Viewport3D } from './components/Viewport3D';
import { ContourEditor2D } from './components/ContourEditor2D';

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
  floorMinMm: 2.0,
  magnets: true,
  screws: false,
  stackingLip: true,
  fingerNotches: true,
  shadowboardInlay: true,
  inlayThicknessMm: 0.6,
  bodyColor: '#292524',
  inlayColor: '#f59e0b',
  printerBedMm: 220,
  autoSplit: true,
  labelText: '',
  labelSizeMm: 7.5,
  labelStyle: 'flush',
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
  const [paper, setPaper] = useState<PaperType>('A4');
  const [measuredBarInput, setMeasuredBarInput] = useState<string>('100');
  const [measuredBarMm, setMeasuredBarMm] = useState<number>(100);
  const [workspace, setWorkspace] = useState<RectifiedWorkspace | null>(null);
  const [threshold, setThreshold] = useState<number>(58);
  const [objectHeightMm, setObjectHeightMm] = useState<number>(22);
  const [parallaxRatio, setParallaxRatio] = useState<number>(1.0);
  const [brushMode, setBrushMode] = useState<'none' | 'add' | 'erase'>('none');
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
  const [activeView, setActiveView] = useState<'split' | '2d' | '3d'>('split');
  const [statusMsg, setStatusMsg] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    try {
      localStorage.setItem(LIB_STORAGE_KEY, JSON.stringify(library.slice(0, 30)));
    } catch {
      // ignore storage quota errors
    }
  }, [library]);

  const paperScale = Math.max(0.75, Math.min(1.25, (Number.isFinite(measuredBarMm) && measuredBarMm > 0 ? measuredBarMm : 100) / 100));

  // Process an HTMLCanvasElement through full ArUco + pose + segmentation pipeline
  const runCalibrationOnCanvas = (srcCanvas: HTMLCanvasElement, defaultH = objectHeightMm, scaleOverride?: number) => {
    setErrorMsg('');
    setStatusMsg('Detectando marcadores ArUco y calculando pose 3D...');
    try {
      const s = scaleOverride ?? paperScale;
      const ws = calibrateAndRectifyPhoto(srcCanvas, paper);
      setWorkspace(ws);
      setThreshold(ws.defaultThreshold);
      const extracted = extractToolsFromWorkspace(ws, defaultH, parallaxRatio, 0.55, s);
      setScannedTools(extracted);
      setPlateTools(extracted);
      setStatusMsg(
        ws.pose.mode === 'aruco'
          ? `${ws.pose.markersFound}/4 ArUco OK · Cámara a ${Math.round(ws.pose.camZ * s)} mm (${ws.pose.tiltDeg.toFixed(1)}° incl.)`
          : `Sin ArUco (${ws.pose.markersFound}/4) · Usando bordes de folio ${paper}`
      );
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Error procesando imagen');
    }
  };

  const handleLoadDemo = () => {
    const demoCanvas = generateSyntheticDemoCanvas(paper);
    setMeasuredBarInput('100');
    setMeasuredBarMm(100);
    setObjectHeightMm(24);
    setParallaxRatio(1.0);
    runCalibrationOnCanvas(demoCanvas, 24, 1.0);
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
      runCalibrationOnCanvas(c);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setErrorMsg('No se pudo leer la imagen.');
    };
    img.src = url;
  };

  // Re-threshold mask live when slider changes
  const handleThresholdChange = (newT: number) => {
    setThreshold(newT);
    if (!workspace) return;
    const { width, height } = workspace.roiData;
    const updatedMask = thresholdAndCleanMask(workspace.scoreMap, width, height, newT);
    const updatedWs = { ...workspace, mask: updatedMask };
    setWorkspace(updatedWs);
    const extracted = extractToolsFromWorkspace(updatedWs, objectHeightMm, parallaxRatio, 0.55, paperScale);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Re-extract after brush paint/erase stroke
  const handleMaskStrokeEnd = () => {
    if (!workspace) return;
    const extracted = extractToolsFromWorkspace(workspace, objectHeightMm, parallaxRatio, 0.55, paperScale);
    setScannedTools(extracted);
    setPlateTools(extracted);
  };

  // Recompute parallax live when height slider changes
  const handleHeightParallaxChange = (newH: number, newRatio: number) => {
    setObjectHeightMm(newH);
    setParallaxRatio(newRatio);
    if (!workspace) return;
    const updScanned = scannedTools.map((t) => recomputeToolParallax(t, workspace.pose, newH, newRatio, paperScale));
    setScannedTools(updScanned);
    setPlateTools((prev) =>
      prev.map((p) => {
        const match = updScanned.find((u) => u.id === p.id);
        return match ? { ...match, offsetX: p.offsetX, offsetY: p.offsetY, rotationDeg: p.rotationDeg } : p;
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
    const updScanned = scannedTools.map((t) =>
      recomputeToolParallax(t, workspace.pose, objectHeightMm, parallaxRatio, s)
    );
    setScannedTools(updScanned);
    setPlateTools((prev) =>
      prev.map((p) => {
        const match = updScanned.find((u) => u.id === p.id);
        return match ? { ...match, offsetX: p.offsetX, offsetY: p.offsetY, rotationDeg: p.rotationDeg } : p;
      })
    );
    if (workspace.pose.mode === 'aruco') {
      setStatusMsg(
        `${workspace.pose.markersFound}/4 ArUco OK · Cámara a ${Math.round(workspace.pose.camZ * s)} mm (${workspace.pose.tiltDeg.toFixed(1)}° incl.)`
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
    () => (plateTools.length ? Math.max(...plateTools.map((t) => t.maxParallaxShiftMm)) : 0),
    [plateTools]
  );

  const handleSaveToLibrary = (tool: ToolTrace) => {
    const label = prompt('Nombre para guardar en tu librería local:', tool.name) || tool.name;
    const saved: ToolTrace = { ...tool, id: `lib_${Date.now()}`, name: label, offsetX: 0, offsetY: 0, rotationDeg: 0 };
    setLibrary((prev) => [saved, ...prev]);
  };

  const handleAddFromLibrary = (tool: ToolTrace) => {
    // Place next to existing tools on the plate cleanly
    const shiftY = plateTools.length * 42;
    setPlateTools((prev) => [
      ...prev,
      { ...tool, id: `plate_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, offsetX: 0, offsetY: shiftY },
    ]);
  };

  const handleQuickFitRingDownload = async () => {
    if (!plateTools.length) return;
    const ringCad = await buildCadInBrowser(plateTools, { ...binCfg, mode: 'fit_test_ring' });
    triggerDownload(buildBinaryStlBlob(ringCad.mainParts), 'GridSnap_FitTestRing_3min.stl');
  };

  return (
    <div className="flex min-h-screen flex-col bg-stone-950 text-stone-100">
      {/* Top Precision Header */}
      <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-stone-800 bg-stone-950/90 px-4 py-3 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-amber-500 text-stone-950 shadow-sm shadow-amber-500/30">
            <Grid3X3 className="h-5 w-5 stroke-[2.4]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight text-stone-50">GridSnap</h1>
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-mono font-semibold text-emerald-300 border border-emerald-500/30">
                100% LOCAL · MIT
              </span>
            </div>
            <p className="text-[11px] text-stone-400">
              Foto → Gridfinity / Bandeja / SVG 1:1 con corrección real de paralaje 3D
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            href={GRIDSNAP_GITHUB_URL}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-900 px-3 py-1.5 text-xs font-medium text-stone-200 hover:border-stone-500 hover:bg-stone-800"
          >
            <Github className="h-3.5 w-3.5 text-stone-300" />
            GitHub
          </a>
          <button
            onClick={() => downloadCalibrationPdf(paper)}
            className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-900 px-3 py-1.5 text-xs font-medium text-stone-200 hover:border-stone-500 hover:bg-stone-800 cursor-pointer"
          >
            <FileDown className="h-3.5 w-3.5 text-amber-400" />
            Plantilla PDF {paper}
          </button>
          <button
            onClick={handleLoadDemo}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-stone-950 hover:bg-amber-400 cursor-pointer shadow-sm shadow-amber-500/20"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Probar Demo 3D
          </button>
        </div>
      </header>

      {/* Main 2-column Studio */}
      <div className="grid flex-1 grid-cols-1 gap-4 p-4 lg:grid-cols-[380px_1fr]">
        {/* LEFT SIDEBAR — Controls */}
        <aside className="flex flex-col gap-3 overflow-y-auto pr-0.5">
          {/* Card 1: Photo & Calibration */}
          <section className="rounded-xl border border-stone-800 bg-stone-900/70 p-3.5">
            <div className="mb-2.5 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-stone-300">
                <Camera className="h-3.5 w-3.5 text-amber-400" />
                1. Foto y Calibración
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
              capture="environment"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFileUpload(f);
              }}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              className="flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-stone-600 bg-stone-950/60 py-3 text-xs font-medium text-stone-200 hover:border-amber-500 hover:text-amber-300 cursor-pointer"
            >
              <Upload className="h-4 w-4 text-amber-400" />
              Subir foto o abrir cámara del móvil
            </button>

            {/* 100 mm Printed Bar Scale Calibration */}
            <div className="mt-3 rounded-lg border border-stone-800 bg-stone-950/60 p-2.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-stone-200">Escala papel (barra 100 mm)</span>
                {Math.abs(measuredBarMm - 100) >= 0.05 ? (
                  <button
                    onClick={() => handleMeasuredBarChange('100')}
                    className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[10px] text-amber-300 border border-amber-500/40 hover:bg-amber-500/30 cursor-pointer"
                    title="Restablecer a 100.0 mm"
                  >
                    {(paperScale * 100).toFixed(1)}% · Reset
                  </button>
                ) : (
                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300 border border-emerald-500/30">
                    100% exacto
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
              <p className="mt-1.5 text-[10px] leading-relaxed text-stone-400">
                Mide la línea superior de 100 mm en el folio impreso. Si tu impresora redujo la hoja (ej. 96,5 mm), introdúcelo aquí y se recalibra todo al vuelo.
              </p>
            </div>

            {statusMsg && (
              <div className="mt-2.5 flex items-center gap-1.5 rounded-md bg-emerald-950/50 border border-emerald-800/60 px-2.5 py-1.5 text-[11px] font-mono text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                <span>{statusMsg}</span>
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
                2. Paralaje 3D y Contorno
              </span>
              {maxParallaxMm > 0.1 && (
                <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                  −{maxParallaxMm.toFixed(1)} mm corregido
                </span>
              )}
            </h2>

            <div className="space-y-3 text-xs">
              <div>
                <div className="mb-1 flex justify-between">
                  <span className="text-stone-300">Altura/grosor herramienta (h)</span>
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
                    Borde plano (100% h)
                  </button>
                  <button
                    onClick={() => handleHeightParallaxChange(objectHeightMm, 0.5)}
                    className={`flex-1 rounded py-1 border cursor-pointer ${
                      parallaxRatio === 0.5
                        ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                        : 'border-stone-700 bg-stone-950 text-stone-400'
                    }`}
                  >
                    Mango cilíndrico (50% h)
                  </button>
                </div>
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span className="text-stone-300">Supresión de sombras (umbral)</span>
                  <span className="font-mono text-stone-300">{threshold}</span>
                </div>
                <input
                  type="range"
                  min={22}
                  max={150}
                  value={threshold}
                  disabled={!workspace}
                  onChange={(e) => handleThresholdChange(Number(e.target.value))}
                  className="w-full disabled:opacity-40"
                />
              </div>

              {/* Interactive Mask Paint/Erase Brush */}
              <div className="flex items-center justify-between gap-1.5 pt-1">
                <span className="text-[11px] text-stone-400">Retoque manual 2D:</span>
                <div className="flex gap-1">
                  <button
                    onClick={() => setBrushMode(brushMode === 'add' ? 'none' : 'add')}
                    className={`flex items-center gap-1 rounded px-2 py-1 text-[11px] border cursor-pointer ${
                      brushMode === 'add'
                        ? 'border-amber-400 bg-amber-500 text-stone-950 font-semibold'
                        : 'border-stone-700 bg-stone-950 text-stone-300'
                    }`}
                  >
                    <Brush className="h-3 w-3" /> Añadir
                  </button>
                  <button
                    onClick={() => setBrushMode(brushMode === 'erase' ? 'none' : 'erase')}
                    className={`flex items-center gap-1 rounded px-2 py-1 text-[11px] border cursor-pointer ${
                      brushMode === 'erase'
                        ? 'border-red-400 bg-red-500 text-white font-semibold'
                        : 'border-stone-700 bg-stone-950 text-stone-300'
                    }`}
                  >
                    <Eraser className="h-3 w-3" /> Borrar
                  </button>
                </div>
              </div>
              {brushMode !== 'none' && (
                <div className="flex items-center gap-2 text-[11px] text-stone-400">
                  <span>Radio pincel:</span>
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
              3. Configuración 3D
            </h2>

            {/* Mode selector */}
            <div className="mb-3 grid grid-cols-3 gap-1 rounded-lg bg-stone-950 p-1 text-[11px] font-medium border border-stone-800">
              {(
                [
                  ['gridfinity', 'Gridfinity'],
                  ['flat_tray', 'Bandeja plana'],
                  ['fit_test_ring', 'Anillo 3 min'],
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
                  <span className="text-stone-300">Holgura de encaje (por lado)</span>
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
                <div>
                  <div className="mb-1 flex justify-between">
                    <span className="text-stone-300">Profundidad del hueco</span>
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
              )}

              {binCfg.mode === 'gridfinity' && (
                <div className="space-y-2 rounded-lg border border-stone-800 bg-stone-950/60 p-2.5">
                  <label className="flex items-center justify-between text-[11px]">
                    <span className="text-stone-300">Auto-ajustar rejilla mínima (42 mm)</span>
                    <input
                      type="checkbox"
                      checked={binCfg.autoGrid}
                      onChange={(e) => setBinCfg((c) => ({ ...c, autoGrid: e.target.checked }))}
                    />
                  </label>
                  {!binCfg.autoGrid && (
                    <div className="grid grid-cols-2 gap-2 pt-1">
                      <label className="text-[11px] text-stone-400">
                        Unidades X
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
                        Unidades Y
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
                    <span className="text-[11px] text-stone-300">Altura mínima (unidades 7 mm)</span>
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
                  <span>Rebajes dedos</span>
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
                      <span>Imanes 6×2</span>
                    </label>
                    <label className="flex items-center gap-2 rounded border border-stone-800 bg-stone-950/60 px-2.5 py-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={binCfg.stackingLip}
                        onChange={(e) => setBinCfg((c) => ({ ...c, stackingLip: e.target.checked }))}
                      />
                      <span>Labio apilable</span>
                    </label>
                    <label className="flex items-center gap-2 rounded border border-stone-800 bg-stone-950/60 px-2.5 py-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={binCfg.screws}
                        onChange={(e) => setBinCfg((c) => ({ ...c, screws: e.target.checked }))}
                      />
                      <span>Tornillos M3</span>
                    </label>
                  </>
                )}
              </div>

              {/* 2-Color Shadowboard + Printer Bed Auto-Split */}
              {binCfg.mode !== 'fit_test_ring' && (
                <div className="space-y-2 rounded-lg border border-amber-500/25 bg-amber-500/5 p-2.5">
                  <label className="flex items-center justify-between text-[11px] font-medium text-amber-200 cursor-pointer">
                    <span className="flex items-center gap-1.5">
                      <Layers className="h-3.5 w-3.5 text-amber-400" />
                      Fondo contraste 2 colores (3MF AD5X/AMS)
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
                        Caja
                        <input
                          type="color"
                          value={binCfg.bodyColor}
                          onChange={(e) => setBinCfg((c) => ({ ...c, bodyColor: e.target.value }))}
                          className="h-5 w-7 cursor-pointer rounded border-0 bg-transparent"
                        />
                      </label>
                      <label className="flex items-center gap-1.5 text-stone-300">
                        Fondo hueco
                        <input
                          type="color"
                          value={binCfg.inlayColor}
                          onChange={(e) => setBinCfg((c) => ({ ...c, inlayColor: e.target.value }))}
                          className="h-5 w-7 cursor-pointer rounded border-0 bg-transparent"
                        />
                      </label>
                    </div>
                  )}

                  {/* Multicolor / Engraved Tool Label (Words & Numbers!) */}
                  <div className="space-y-2 border-t border-stone-800 pt-2">
                    <label className="flex items-center justify-between text-[11px] font-medium text-stone-200">
                      <span className="flex items-center gap-1.5">
                        <Type className="h-3.5 w-3.5 text-amber-400" />
                        Etiqueta herramienta (letras / números)
                      </span>
                      {binCfg.labelText.trim() && (
                        <button
                          onClick={() => setBinCfg((c) => ({ ...c, labelText: '' }))}
                          className="text-[10px] text-stone-400 hover:text-stone-200 cursor-pointer"
                        >
                          Quitar
                        </button>
                      )}
                    </label>
                    <input
                      type="text"
                      maxLength={24}
                      placeholder="Ej: 10mm · TORX T20 · ALICATES"
                      value={binCfg.labelText}
                      onChange={(e) => setBinCfg((c) => ({ ...c, labelText: e.target.value }))}
                      className="w-full rounded-md border border-stone-700 bg-stone-950 px-2.5 py-1.5 font-mono text-xs text-stone-100 placeholder:text-stone-600 focus:border-amber-500 focus:outline-none"
                    />
                    {binCfg.labelText.trim() && (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <label className="flex items-center gap-1.5 text-stone-200 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={binCfg.labelMulticolor}
                              onChange={(e) => setBinCfg((c) => ({ ...c, labelMulticolor: e.target.checked }))}
                            />
                            <span>Texto multicolor (3MF)</span>
                          </label>
                          {binCfg.labelMulticolor && (
                            <div className="flex items-center gap-1.5">
                              <span className="rounded bg-stone-900 px-1.5 py-0.5 font-mono text-[10px] text-amber-300 border border-stone-700">
                                Ext {binCfg.shadowboardInlay && binCfg.labelColor.toLowerCase() !== binCfg.inlayColor.toLowerCase() ? '3' : '2'}
                              </span>
                              <input
                                type="color"
                                title="Color del texto (si es igual al fondo usa Extrusor 2; si es distinto usa Extrusor 3)"
                                value={binCfg.labelColor}
                                onChange={(e) => setBinCfg((c) => ({ ...c, labelColor: e.target.value }))}
                                className="h-5 w-7 cursor-pointer rounded border-0 bg-transparent"
                              />
                            </div>
                          )}
                        </div>
                        <div className="flex items-center justify-between text-[11px] text-stone-400">
                          <span>Tamaño texto</span>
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
                        <div className="flex gap-1.5 text-[11px]">
                          <button
                            onClick={() => setBinCfg((c) => ({ ...c, labelStyle: 'flush' }))}
                            className={`flex-1 rounded py-1 border cursor-pointer ${
                              binCfg.labelStyle === 'flush'
                                ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                                : 'border-stone-700 bg-stone-950 text-stone-400'
                            }`}
                          >
                            {binCfg.labelMulticolor ? 'Enrasado (liso)' : 'Grabado (hundido)'}
                          </button>
                          <button
                            onClick={() => setBinCfg((c) => ({ ...c, labelStyle: 'raised' }))}
                            className={`flex-1 rounded py-1 border cursor-pointer ${
                              binCfg.labelStyle === 'raised'
                                ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                                : 'border-stone-700 bg-stone-950 text-stone-400'
                            }`}
                          >
                            En relieve (+0,6 mm)
                          </button>
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="flex items-center justify-between border-t border-stone-800 pt-2 text-[11px]">
                    <span className="text-stone-400">Cama + Auto-Split cola de milano:</span>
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

          {/* Card 4: Multi-Tool Plate & Local Library */}
          <section className="rounded-xl border border-stone-800 bg-stone-900/70 p-3.5">
            <h2 className="mb-2 flex items-center justify-between text-xs font-bold uppercase tracking-wider text-stone-300">
              <span>Herramientas en la caja ({plateTools.length})</span>
            </h2>
            {plateTools.length === 0 ? (
              <p className="text-[11px] text-stone-500">Escanea una herramienta o añade una de tu librería local.</p>
            ) : (
              <div className="space-y-1.5">
                {plateTools.map((t) => (
                  <div
                    key={t.id}
                    className="flex flex-col gap-1.5 rounded-lg border border-stone-800 bg-stone-950/70 p-2 text-[11px]"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-stone-200">{t.name}</span>
                      <span className="font-mono text-stone-400">
                        {t.widthMm.toFixed(1)}×{t.heightMm.toFixed(1)} mm
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        onClick={() =>
                          setPlateTools((prev) =>
                            prev.map((x) => (x.id === t.id ? { ...x, rotationDeg: (x.rotationDeg + 90) % 360 } : x))
                          )
                        }
                        className="flex items-center gap-1 rounded border border-stone-700 px-1.5 py-0.5 text-stone-300 hover:bg-stone-800 cursor-pointer"
                        title="Rotar 90°"
                      >
                        <RotateCw className="h-3 w-3" /> {t.rotationDeg}°
                      </button>
                      <button
                        onClick={() => handleSaveToLibrary(t)}
                        className="rounded border border-stone-700 px-1.5 py-0.5 text-amber-300 hover:bg-stone-800 cursor-pointer"
                      >
                        Guardar
                      </button>
                      <button
                        onClick={() => setPlateTools((prev) => prev.filter((x) => x.id !== t.id))}
                        className="ml-auto rounded p-0.5 text-stone-500 hover:text-red-400 cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {library.length > 0 && (
              <div className="mt-3 border-t border-stone-800 pt-2.5">
                <p className="mb-1.5 text-[10px] font-bold uppercase tracking-wider text-stone-400">
                  Mi librería guardada ({library.length})
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {library.map((lt) => (
                    <button
                      key={lt.id}
                      onClick={() => handleAddFromLibrary(lt)}
                      className="flex items-center gap-1 rounded-md border border-stone-700 bg-stone-950 px-2 py-1 text-[11px] text-stone-300 hover:border-amber-500 hover:text-amber-300 cursor-pointer"
                    >
                      <Plus className="h-3 w-3" />
                      {lt.name}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </section>
        </aside>

        {/* RIGHT MAIN WORKSPACE — 2D + 3D + Export Bar */}
        <main className="flex min-h-[580px] flex-col gap-3">
          {/* View Tabs + Export Actions */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-stone-800 bg-stone-900/70 px-3 py-2">
            <div className="flex rounded-lg bg-stone-950 p-0.5 text-xs border border-stone-800">
              {(
                [
                  ['split', 'Vista Dual 2D + 3D'],
                  ['2d', 'Solo Contorno 2D'],
                  ['3d', 'Solo Modelo 3D'],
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
                  const useThird =
                    binCfg.shadowboardInlay &&
                    binCfg.labelMulticolor &&
                    binCfg.labelText.trim().length > 0 &&
                    binCfg.labelColor.toLowerCase() !== binCfg.inlayColor.toLowerCase();
                  const colorCount =
                    1 +
                    (cad.inlayParts.length > 0 ? 1 : 0) +
                    (cad.labelParts.length > 0 && (cad.inlayParts.length === 0 || useThird) ? 1 : 0);
                  const suffix = colorCount > 1 ? `_${colorCount}Color` : '';
                  triggerDownload(
                    buildMulticolor3mfBlob(cad, `GridSnap_${binCfg.mode}`, useThird),
                    `GridSnap_${binCfg.mode}${suffix}.3mf`
                  );
                }}
                className="flex items-center gap-1.5 rounded-lg border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500/25 disabled:opacity-40 cursor-pointer"
              >
                <Layers className="h-3.5 w-3.5" />
                {(() => {
                  const hasFloor = binCfg.mode !== 'fit_test_ring' && binCfg.shadowboardInlay;
                  const hasMultiLbl = binCfg.mode !== 'fit_test_ring' && binCfg.labelMulticolor && binCfg.labelText.trim().length > 0;
                  const third = hasFloor && hasMultiLbl && binCfg.labelColor.toLowerCase() !== binCfg.inlayColor.toLowerCase();
                  const n = 1 + (hasFloor ? 1 : 0) + (hasMultiLbl && (!hasFloor || third) ? 1 : 0);
                  return n > 1 ? `3MF ${n} Colores` : '3MF';
                })()}
              </button>
              <button
                disabled={!plateTools.length}
                onClick={handleQuickFitRingDownload}
                className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-950 px-2.5 py-1.5 text-xs text-stone-200 hover:border-stone-500 disabled:opacity-40 cursor-pointer"
                title="Imprime un anillo fino de prueba en 3 min / 2 g antes de gastar filamento en la caja entera"
              >
                Anillo Prueba (3 min)
              </button>
              <button
                disabled={!plateTools.length}
                onClick={() => triggerDownload(buildSvg1to1Blob(plateTools), 'GridSnap_Cutout_1to1.svg')}
                className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-950 px-2.5 py-1.5 text-xs text-stone-200 hover:border-stone-500 disabled:opacity-40 cursor-pointer"
                title="SVG a escala exacta 1:1 en milímetros para Cricut, corte láser o espuma EVA"
              >
                <Scissors className="h-3.5 w-3.5 text-sky-400" />
                SVG 1:1
              </button>
            </div>
          </div>

          {/* Interactive 2D & 3D Canvases */}
          <div
            className={`grid flex-1 gap-3 ${
              activeView === 'split' ? 'grid-cols-1 xl:grid-cols-2' : 'grid-cols-1'
            }`}
          >
            {(activeView === 'split' || activeView === '2d') && (
              <div className="min-h-[420px]">
                <ContourEditor2D
                  workspace={workspace}
                  tools={scannedTools}
                  brushMode={brushMode}
                  brushRadiusMm={brushRadiusMm}
                  showFingerNotches={binCfg.fingerNotches}
                  paperScale={paperScale}
                  onMaskStrokeEnd={handleMaskStrokeEnd}
                />
              </div>
            )}
            {(activeView === 'split' || activeView === '3d') && (
              <div className="min-h-[420px]">
                <Viewport3D
                  cad={cad}
                  bodyColor={binCfg.bodyColor}
                  inlayColor={binCfg.inlayColor}
                  labelColor={binCfg.labelColor}
                  loading={cadLoading}
                />
              </div>
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
