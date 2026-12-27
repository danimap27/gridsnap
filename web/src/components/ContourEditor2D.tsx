import { useEffect, useRef, useState } from 'react';
import { Lang, SamPoint, ToolTrace } from '../lib/types';
import { RectifiedWorkspace } from '../lib/vision';
import { STRINGS } from '../lib/i18n';

interface Props {
  workspace: RectifiedWorkspace | null;
  tools: ToolTrace[];
  brushMode: 'none' | 'add' | 'erase' | 'sample_shadow' | 'sam_add' | 'sam_remove';
  brushRadiusMm: number;
  showFingerNotches: boolean;
  showIslands?: boolean;
  samPoints?: SamPoint[];
  paperScale?: number;
  lang?: Lang;
  onMaskStrokeEnd: () => void;
  onPickShadowPixel?: (px: number, py: number) => void;
  onSamPoint?: (pt: SamPoint) => void;
}

export function ContourEditor2D({
  workspace,
  tools,
  brushMode,
  brushRadiusMm,
  showFingerNotches,
  showIslands = false,
  samPoints = [],
  paperScale = 1.0,
  lang = 'es',
  onMaskStrokeEnd,
  onPickShadowPixel,
  onSamPoint,
}: Props) {
  const t = STRINGS[lang];
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [drawing, setDrawing] = useState(false);

  const redraw = () => {
    const canvas = canvasRef.current;
    if (!canvas || !workspace) return;
    const { roiData, mask, pxPerMm, roiOffsetMm } = workspace;
    const W = roiData.width;
    const H = roiData.height;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    const ctx = canvas.getContext('2d')!;
    // Draw rectified workspace photo
    ctx.putImageData(roiData, 0, 0);

    // Subtle 10mm reference grid overlay (visual only, never affects CV!)
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.08)';
    ctx.lineWidth = 1;
    const step = 10 * pxPerMm;
    ctx.beginPath();
    for (let x = step; x < W; x += step) { ctx.moveTo(x, 0); ctx.lineTo(x, H); }
    for (let y = step; y < H; y += step) { ctx.moveTo(0, y); ctx.lineTo(W, y); }
    ctx.stroke();

    // Semi-transparent mask highlight
    const ov = ctx.createImageData(W, H);
    for (let i = 0; i < W * H; i++) {
      if (mask[i]) {
        ov.data[i * 4] = 245;
        ov.data[i * 4 + 1] = 158;
        ov.data[i * 4 + 2] = 11;
        ov.data[i * 4 + 3] = 75;
      }
    }
    const tmp = document.createElement('canvas');
    tmp.width = W; tmp.height = H;
    tmp.getContext('2d')!.putImageData(ov, 0, 0);
    ctx.drawImage(tmp, 0, 0);

    // Overlay RAW (dashed red) vs PARALLAX-CORRECTED (solid amber) contours + finger scoops (cyan)
    for (const tool of tools) {
      const sheetToPx = (pt: { x: number; y: number }) => ({
        x: (pt.x - roiOffsetMm.x) * pxPerMm,
        y: (pt.y - roiOffsetMm.y) * pxPerMm,
      });
      const s = Math.max(0.5, Math.min(1.5, paperScale));
      const centeredToPx = (pt: { x: number; y: number }) => ({
        x: (tool.sheetCentroidMm.x + pt.x / s - roiOffsetMm.x) * pxPerMm,
        y: (tool.sheetCentroidMm.y - pt.y / s - roiOffsetMm.y) * pxPerMm,
      });

      // Raw uncorrected 2D outline (dashed crimson) — hugs exact Z=0 silhouette in rectified photo!
      if (tool.maxParallaxShiftMm > 0.25 && tool.rawSheetPolygonMm.length > 2) {
        ctx.save();
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.9)';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        tool.rawSheetPolygonMm.forEach((p, idx) => {
          const q = sheetToPx(p);
          if (idx === 0) ctx.moveTo(q.x, q.y);
          else ctx.lineTo(q.x, q.y);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      }

      // Parallax-corrected final outline (crisp solid amber)
      if (tool.correctedSheetPolygonMm.length > 2) {
        ctx.save();
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        tool.correctedSheetPolygonMm.forEach((p, idx) => {
          const q = sheetToPx(p);
          if (idx === 0) ctx.moveTo(q.x, q.y);
          else ctx.lineTo(q.x, q.y);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      }

      // Optional internal islands (e.g., scissor finger rings -> central locking pillars!)
      if (showIslands && tool.holePolygonsMm && tool.holePolygonsMm.length > 0) {
        ctx.save();
        ctx.strokeStyle = '#34d399';
        ctx.fillStyle = 'rgba(16, 185, 129, 0.22)';
        ctx.lineWidth = 2.0;
        ctx.setLineDash([5, 3]);
        for (const hPoly of tool.holePolygonsMm) {
          if (hPoly.length < 3) continue;
          ctx.beginPath();
          hPoly.forEach((p, idx) => {
            const q = centeredToPx(p);
            if (idx === 0) ctx.moveTo(q.x, q.y);
            else ctx.lineTo(q.x, q.y);
          });
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }

      // Auto PCA finger scoops
      if (showFingerNotches) {
        ctx.save();
        ctx.strokeStyle = '#38bdf8';
        ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
        ctx.lineWidth = 1.8;
        for (const n of tool.fingerNotches) {
          const q = centeredToPx({ x: n.x, y: n.y });
          ctx.beginPath();
          ctx.arc(q.x, q.y, (n.radius / s) * pxPerMm, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    // Draw interactive SlimSAM prompt points (+ green / - red)
    if (samPoints.length > 0) {
      ctx.save();
      const rDot = Math.max(8, Math.round(2.4 * pxPerMm));
      for (const pt of samPoints) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, rDot, 0, Math.PI * 2);
        ctx.fillStyle = pt.label === 1 ? '#10b981' : '#ef4444';
        ctx.fill();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
        // Draw crisp + or - inside marker
        ctx.beginPath();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2.2;
        const arm = rDot * 0.48;
        ctx.moveTo(pt.x - arm, pt.y);
        ctx.lineTo(pt.x + arm, pt.y);
        if (pt.label === 1) {
          ctx.moveTo(pt.x, pt.y - arm);
          ctx.lineTo(pt.x, pt.y + arm);
        }
        ctx.stroke();
      }
      ctx.restore();
    }
  };

  useEffect(() => {
    redraw();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workspace, tools, showFingerNotches, showIslands, samPoints, paperScale]);

  const paintAt = (clientX: number, clientY: number) => {
    if (!workspace || brushMode === 'none' || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = Math.round(((clientX - rect.left) / rect.width) * workspace.roiData.width);
    const y = Math.round(((clientY - rect.top) / rect.height) * workspace.roiData.height);
    const r = Math.max(2, Math.round(brushRadiusMm * workspace.pxPerMm));
    const W = workspace.roiData.width;
    const H = workspace.roiData.height;
    const val = brushMode === 'add' ? 1 : 0;
    for (let dy = -r; dy <= r; dy++) {
      const yy = y + dy;
      if (yy < 1 || yy >= H - 1) continue;
      for (let dx = -r; dx <= r; dx++) {
        if (dx * dx + dy * dy > r * r) continue;
        const xx = x + dx;
        if (xx < 1 || xx >= W - 1) continue;
        workspace.mask[yy * W + xx] = val;
      }
    }
    redraw();
  };

  if (!workspace) {
    return (
      <div className="flex h-full w-full flex-col items-center justify-center rounded-xl border border-dashed border-stone-700 bg-stone-900/50 p-6 text-center text-stone-400">
        <p className="text-sm font-medium text-stone-200">{t.noPhotoTitle}</p>
        <p className="mt-1 max-w-xs text-xs text-stone-400">{t.noPhotoDesc}</p>
      </div>
    );
  }

  return (
    <div className="relative flex h-full w-full items-center justify-center overflow-hidden rounded-xl border border-stone-800 bg-stone-950 p-2">
      <canvas
        ref={canvasRef}
        className={`max-h-full max-w-full rounded object-contain shadow-lg ${
          brushMode !== 'none' ? 'cursor-crosshair' : 'cursor-default'
        }`}
        onContextMenu={(e) => {
          if (brushMode === 'sam_add' || brushMode === 'sam_remove') e.preventDefault();
        }}
        onPointerDown={(e) => {
          if (brushMode === 'none') return;
          if (brushMode === 'sam_add' || brushMode === 'sam_remove') {
            if (!workspace || !canvasRef.current || !onSamPoint) return;
            const rect = canvasRef.current.getBoundingClientRect();
            const px = Math.round(((e.clientX - rect.left) / rect.width) * workspace.roiData.width);
            const py = Math.round(((e.clientY - rect.top) / rect.height) * workspace.roiData.height);
            const isRightClick = e.button === 2;
            const label: 1 | 0 = isRightClick ? 0 : brushMode === 'sam_add' ? 1 : 0;
            onSamPoint({ x: px, y: py, label });
            return;
          }
          if (brushMode === 'sample_shadow') {
            if (!workspace || !canvasRef.current || !onPickShadowPixel) return;
            const rect = canvasRef.current.getBoundingClientRect();
            const px = Math.round(((e.clientX - rect.left) / rect.width) * workspace.roiData.width);
            const py = Math.round(((e.clientY - rect.top) / rect.height) * workspace.roiData.height);
            onPickShadowPixel(px, py);
            return;
          }
          setDrawing(true);
          e.currentTarget.setPointerCapture(e.pointerId);
          paintAt(e.clientX, e.clientY);
        }}
        onPointerMove={(e) => {
          if (drawing) paintAt(e.clientX, e.clientY);
        }}
        onPointerUp={() => {
          if (drawing) {
            setDrawing(false);
            onMaskStrokeEnd();
          }
        }}
      />
      {brushMode === 'sample_shadow' && (
        <div className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-lg border border-sky-400/70 bg-sky-950/90 px-3 py-1.5 text-xs font-medium text-sky-100 shadow-lg">
          {lang === 'es'
            ? '🎯 Haz clic sobre la sombra gris en la foto para eliminarla'
            : '🎯 Click directly on the gray shadow in the photo to remove it'}
        </div>
      )}
      {(brushMode === 'sam_add' || brushMode === 'sam_remove') && (
        <div
          className={`pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-lg border px-3 py-1.5 text-xs font-medium shadow-lg ${
            brushMode === 'sam_add'
              ? 'border-emerald-400/70 bg-emerald-950/90 text-emerald-100'
              : 'border-red-400/70 bg-red-950/90 text-red-100'
          }`}
        >
          {brushMode === 'sam_add'
            ? lang === 'es'
              ? '✨ Toca sobre la pieza para incluirla (clic derecho = quitar)'
              : '✨ Tap the tool to include it (right-click = exclude)'
            : lang === 'es'
              ? '✂️ Toca la sombra o zona que sobra para excluirla'
              : '✂️ Tap shadow or unwanted area to exclude it'}
        </div>
      )}
      <div className="pointer-events-none absolute top-3 left-3 flex flex-wrap gap-1.5 text-[10px] sm:text-[11px] font-mono">
        <span className="rounded bg-stone-950/85 px-2 py-0.5 text-amber-300 border border-amber-500/40">
          ▬ {lang === 'es' ? 'Contorno corregido' : 'Corrected contour'}
        </span>
        <span className="rounded bg-stone-950/85 px-2 py-0.5 text-red-400 border border-red-500/40">
          --- {lang === 'es' ? '2D sin paralaje' : 'Raw 2D'}
        </span>
        {showFingerNotches && (
          <span className="rounded bg-stone-950/85 px-2 py-0.5 text-sky-300 border border-sky-500/40">
            ◯ {lang === 'es' ? 'Rebajes dedos' : 'Finger scoops'}
          </span>
        )}
      </div>
    </div>
  );
}
