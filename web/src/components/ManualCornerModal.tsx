import { useEffect, useRef, useState } from 'react';
import { Check, X } from 'lucide-react';
import { Lang, Point2D } from '../lib/types';
import { STRINGS } from '../lib/i18n';

interface Props {
  sourceCanvas: HTMLCanvasElement;
  initialCorners?: Point2D[];
  lang: Lang;
  onApply: (cornersPx: Point2D[]) => void;
  onClose: () => void;
}

const LABELS = ['TL', 'TR', 'BR', 'BL'];

export function ManualCornerModal({ sourceCanvas, initialCorners, lang, onApply, onClose }: Props) {
  const t = STRINGS[lang];
  const imgW = sourceCanvas.width;
  const imgH = sourceCanvas.height;
  const [corners, setCorners] = useState<Point2D[]>(
    initialCorners && initialCorners.length === 4
      ? initialCorners
      : [
          { x: imgW * 0.1, y: imgH * 0.08 },
          { x: imgW * 0.9, y: imgH * 0.08 },
          { x: imgW * 0.9, y: imgH * 0.92 },
          { x: imgW * 0.1, y: imgH * 0.92 },
        ]
  );
  const [activeIdx, setActiveIdx] = useState<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const loupeRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    c.width = imgW;
    c.height = imgH;
    const ctx = c.getContext('2d')!;
    ctx.drawImage(sourceCanvas, 0, 0);

    // Draw perspective quad
    ctx.save();
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = Math.max(2, imgW * 0.004);
    ctx.beginPath();
    corners.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.closePath();
    ctx.stroke();

    // Draw corner handles
    const r = Math.max(14, imgW * 0.02);
    corners.forEach((p, idx) => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = activeIdx === idx ? 'rgba(245, 158, 11, 0.95)' : 'rgba(245, 158, 11, 0.55)';
      ctx.fill();
      ctx.lineWidth = Math.max(2, imgW * 0.003);
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      ctx.fillStyle = '#0c0a09';
      ctx.font = `bold ${Math.round(r * 0.85)}px monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(LABELS[idx], p.x, p.y);
    });
    ctx.restore();

    // Update 3x magnifier loupe when dragging
    if (activeIdx !== null && loupeRef.current) {
      const lc = loupeRef.current;
      const lctx = lc.getContext('2d')!;
      const p = corners[activeIdx];
      const patch = Math.round(Math.min(imgW, imgH) * 0.1);
      lctx.clearRect(0, 0, lc.width, lc.height);
      lctx.drawImage(
        sourceCanvas,
        p.x - patch / 2,
        p.y - patch / 2,
        patch,
        patch,
        0,
        0,
        lc.width,
        lc.height
      );
      lctx.strokeStyle = '#f59e0b';
      lctx.lineWidth = 2;
      lctx.beginPath();
      lctx.moveTo(lc.width / 2, 0);
      lctx.lineTo(lc.width / 2, lc.height);
      lctx.moveTo(0, lc.height / 2);
      lctx.lineTo(lc.width, lc.height / 2);
      lctx.stroke();
    }
  }, [sourceCanvas, corners, activeIdx, imgW, imgH]);

  const toImgCoords = (clientX: number, clientY: number): Point2D => {
    const c = canvasRef.current;
    if (!c) return { x: 0, y: 0 };
    const rect = c.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(imgW, ((clientX - rect.left) / rect.width) * imgW)),
      y: Math.max(0, Math.min(imgH, ((clientY - rect.top) / rect.height) * imgH)),
    };
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xs">
      <div className="flex max-h-[92vh] w-full max-w-3xl flex-col gap-3 rounded-2xl border border-stone-700 bg-stone-900 p-4 shadow-2xl">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-stone-100">{t.cornersTitle}</h3>
            <p className="text-[11px] text-stone-400">{t.cornersDesc}</p>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-800 hover:text-stone-100 cursor-pointer">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="relative flex flex-1 items-center justify-center overflow-hidden rounded-xl bg-stone-950 p-2">
          <canvas
            ref={canvasRef}
            className="max-h-[64vh] max-w-full cursor-crosshair touch-none rounded object-contain"
            onPointerDown={(e) => {
              const p = toImgCoords(e.clientX, e.clientY);
              let best = 0, bestD = Infinity;
              corners.forEach((c, idx) => {
                const d = Math.hypot(c.x - p.x, c.y - p.y);
                if (d < bestD) { bestD = d; best = idx; }
              });
              setActiveIdx(best);
              setCorners((prev) => prev.map((c, idx) => (idx === best ? p : c)));
            }}
            onPointerMove={(e) => {
              if (activeIdx === null) return;
              const p = toImgCoords(e.clientX, e.clientY);
              setCorners((prev) => prev.map((c, idx) => (idx === activeIdx ? p : c)));
            }}
            onPointerUp={() => setActiveIdx(null)}
            onPointerLeave={() => setActiveIdx(null)}
          />

          {activeIdx !== null && (
            <div className="pointer-events-none absolute right-3 top-3 overflow-hidden rounded-full border-2 border-amber-400 bg-stone-950 shadow-xl">
              <canvas ref={loupeRef} width={116} height={116} />
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2">
          <button
            onClick={onClose}
            className="rounded-lg border border-stone-700 bg-stone-950 px-3 py-1.5 text-xs text-stone-300 hover:bg-stone-800 cursor-pointer"
          >
            {t.cancel}
          </button>
          <button
            onClick={() => onApply(corners)}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-1.5 text-xs font-semibold text-stone-950 hover:bg-amber-400 cursor-pointer"
          >
            <Check className="h-3.5 w-3.5" />
            {t.cornersApply}
          </button>
        </div>
      </div>
    </div>
  );
}
