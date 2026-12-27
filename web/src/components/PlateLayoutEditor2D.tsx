import { useRef, useState } from 'react';
import { FlipHorizontal, Hand, LayoutGrid, Maximize2, RotateCw, Trash2 } from 'lucide-react';
import { Lang, Point2D, ToolTrace } from '../lib/types';
import { STRINGS } from '../lib/i18n';

interface Props {
  tools: ToolTrace[];
  lang: Lang;
  gridUnits?: [number, number, number];
  showFingerNotches: boolean;
  onChangeTools: (next: ToolTrace[]) => void;
  onAutoPack: () => void;
}

function transformPt(p: Point2D, deg: number, mirrorX?: boolean): Point2D {
  const px = mirrorX ? -p.x : p.x;
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  return { x: px * c - p.y * s, y: px * s + p.y * c };
}

function invTransformPt(p: Point2D, deg: number, mirrorX?: boolean): Point2D {
  const r = (-deg * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  const rx = p.x * c - p.y * s;
  const ry = p.x * s + p.y * c;
  return { x: mirrorX ? -rx : rx, y: ry };
}

export function PlateLayoutEditor2D({
  tools,
  lang,
  gridUnits,
  showFingerNotches,
  onChangeTools,
  onAutoPack,
}: Props) {
  const t = STRINGS[lang];
  const svgRef = useRef<SVGSVGElement>(null);
  const [selectedId, setSelectedId] = useState<string | null>(tools[0]?.id ?? null);
  const [editNotches, setEditNotches] = useState(false);
  const [snap1mm, setSnap1mm] = useState(true);
  const [dragState, setDragState] = useState<
    | { kind: 'tool'; toolId: string; startX: number; startY: number; origOx: number; origOy: number }
    | { kind: 'notch'; toolId: string; notchIdx: number }
    | null
  >(null);

  const gx = gridUnits?.[0] ?? 4;
  const gy = gridUnits?.[1] ?? 2;
  const viewW = Math.max(gx * 42 + 44, 190);
  const viewH = Math.max(gy * 42 + 44, 130);

  const activeTool = tools.find((x) => x.id === selectedId) ?? tools[0] ?? null;

  const clientToWorldMm = (clientX: number, clientY: number): Point2D => {
    const svg = svgRef.current;
    if (!svg) return { x: 0, y: 0 };
    const rect = svg.getBoundingClientRect();
    const nx = (clientX - rect.left) / Math.max(1, rect.width);
    const ny = (clientY - rect.top) / Math.max(1, rect.height);
    // Preserve aspect ratio mapping matching viewBox centered at (0,0)
    const scale = Math.min(rect.width / viewW, rect.height / viewH);
    const drawW = viewW * scale;
    const drawH = viewH * scale;
    const offX = (rect.width - drawW) / 2;
    const offY = (rect.height - drawH) / 2;
    const wx = ((clientX - rect.left - offX) / drawW - 0.5) * viewW;
    const wy = -(((clientY - rect.top - offY) / drawH - 0.5) * viewH);
    return Number.isFinite(wx) && Number.isFinite(wy) ? { x: wx, y: wy } : { x: (nx - 0.5) * viewW, y: -(ny - 0.5) * viewH };
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragState) return;
    const pt = clientToWorldMm(e.clientX, e.clientY);
    if (dragState.kind === 'tool') {
      let nx = dragState.origOx + (pt.x - dragState.startX);
      let ny = dragState.origOy + (pt.y - dragState.startY);
      if (snap1mm) {
        nx = Math.round(nx);
        ny = Math.round(ny);
      } else {
        nx = Number(nx.toFixed(1));
        ny = Number(ny.toFixed(1));
      }
      onChangeTools(
        tools.map((item) => (item.id === dragState.toolId ? { ...item, offsetX: nx, offsetY: ny } : item))
      );
    } else if (dragState.kind === 'notch') {
      const target = tools.find((item) => item.id === dragState.toolId);
      if (!target) return;
      const local = invTransformPt(
        { x: pt.x - target.offsetX, y: pt.y - target.offsetY },
        target.rotationDeg,
        target.mirrorX
      );
      onChangeTools(
        tools.map((item) => {
          if (item.id !== dragState.toolId) return item;
          const nextNotches = item.fingerNotches.map((n, idx) =>
            idx === dragState.notchIdx ? { ...n, x: Number(local.x.toFixed(1)), y: Number(local.y.toFixed(1)) } : n
          );
          return { ...item, fingerNotches: nextNotches };
        })
      );
    }
  };

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!editNotches || !activeTool || dragState) return;
    const pt = clientToWorldMm(e.clientX, e.clientY);
    const local = invTransformPt(
      { x: pt.x - activeTool.offsetX, y: pt.y - activeTool.offsetY },
      activeTool.rotationDeg,
      activeTool.mirrorX
    );
    onChangeTools(
      tools.map((item) =>
        item.id === activeTool.id
          ? {
              ...item,
              fingerNotches: [
                ...item.fingerNotches,
                { x: Number(local.x.toFixed(1)), y: Number(local.y.toFixed(1)), radius: 10.5 },
              ],
            }
          : item
      )
    );
  };

  const handleCenterAll = () => {
    if (!tools.length) return;
    const avgX = tools.reduce((a, b) => a + b.offsetX, 0) / tools.length;
    const avgY = tools.reduce((a, b) => a + b.offsetY, 0) / tools.length;
    onChangeTools(
      tools.map((x) => ({
        ...x,
        offsetX: Number((x.offsetX - avgX).toFixed(1)),
        offsetY: Number((x.offsetY - avgY).toFixed(1)),
      }))
    );
  };

  if (tools.length === 0) {
    return (
      <div className="flex h-full w-full items-center justify-center rounded-xl border border-dashed border-stone-700 bg-stone-900/50 p-6 text-xs text-stone-400">
        {t.emptyTools}
      </div>
    );
  }

  return (
    <div className="flex h-full w-full flex-col gap-2 rounded-xl border border-stone-800 bg-stone-950 p-2.5">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={onAutoPack}
            className="flex items-center gap-1 rounded-md bg-amber-500/20 border border-amber-500/40 px-2 py-1 font-semibold text-amber-200 hover:bg-amber-500/30 cursor-pointer"
          >
            <LayoutGrid className="h-3 w-3" />
            {t.autoPack}
          </button>
          <button
            onClick={() => setEditNotches((v) => !v)}
            className={`flex items-center gap-1 rounded-md border px-2 py-1 cursor-pointer ${
              editNotches
                ? 'border-sky-400 bg-sky-500/25 text-sky-200 font-semibold'
                : 'border-stone-700 bg-stone-900 text-stone-300 hover:border-stone-500'
            }`}
          >
            <Hand className="h-3 w-3" />
            {t.layoutEditNotches}
          </button>
          <button
            onClick={handleCenterAll}
            className="flex items-center gap-1 rounded-md border border-stone-700 bg-stone-900 px-2 py-1 text-stone-300 hover:border-stone-500 cursor-pointer"
          >
            <Maximize2 className="h-3 w-3" />
            {t.layoutCenter}
          </button>
          <label className="flex items-center gap-1 rounded-md border border-stone-800 bg-stone-900/70 px-2 py-1 text-stone-300 cursor-pointer">
            <input type="checkbox" checked={snap1mm} onChange={(e) => setSnap1mm(e.target.checked)} />
            <span>{t.layoutSnap}</span>
          </label>
        </div>

        {activeTool && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-stone-400">{activeTool.name}:</span>
            <input
              type="range"
              min={0}
              max={359}
              step={1}
              value={activeTool.rotationDeg}
              onChange={(e) => {
                const deg = Number(e.target.value);
                onChangeTools(tools.map((x) => (x.id === activeTool.id ? { ...x, rotationDeg: deg } : x)));
              }}
              className="w-20"
            />
            <span className="w-8 font-mono text-amber-300">{activeTool.rotationDeg}°</span>
            <button
              onClick={() =>
                onChangeTools(
                  tools.map((x) => (x.id === activeTool.id ? { ...x, rotationDeg: (x.rotationDeg + 45) % 360 } : x))
                )
              }
              className="rounded border border-stone-700 bg-stone-900 px-1.5 py-0.5 font-mono text-stone-200 hover:bg-stone-800 cursor-pointer"
              title="+45°"
            >
              <RotateCw className="inline h-3 w-3 mr-0.5" />45°
            </button>
            <button
              onClick={() =>
                onChangeTools(
                  tools.map((x) => (x.id === activeTool.id ? { ...x, mirrorX: !x.mirrorX } : x))
                )
              }
              className={`rounded border px-1.5 py-0.5 cursor-pointer ${
                activeTool.mirrorX
                  ? 'border-amber-500 bg-amber-500/20 text-amber-200'
                  : 'border-stone-700 bg-stone-900 text-stone-300'
              }`}
              title={t.mirrorBtn}
            >
              <FlipHorizontal className="h-3 w-3" />
            </button>
          </div>
        )}
      </div>

      {/* Interactive SVG Gridfinity 42mm Board */}
      <div className="relative flex-1 overflow-hidden rounded-lg border border-stone-800 bg-[#141413]">
        <svg
          ref={svgRef}
          viewBox={`${-viewW / 2} ${-viewH / 2} ${viewW} ${viewH}`}
          className={`h-full w-full select-none ${editNotches ? 'cursor-crosshair' : 'cursor-grab'}`}
          onPointerMove={handlePointerMove}
          onPointerUp={() => setDragState(null)}
          onPointerLeave={() => setDragState(null)}
          onClick={handleSvgClick}
        >
          {/* 42 mm Gridfinity cell outlines */}
          <g>
            {Array.from({ length: gx }).map((_, ix) =>
              Array.from({ length: gy }).map((__, iy) => {
                const cx = (ix - (gx - 1) / 2) * 42;
                const cy = -((iy - (gy - 1) / 2) * 42);
                return (
                  <rect
                    key={`${ix}_${iy}`}
                    x={cx - 20.75}
                    y={cy - 20.75}
                    width={41.5}
                    height={41.5}
                    rx={3.75}
                    fill="rgba(255,255,255,0.025)"
                    stroke="rgba(245,158,11,0.22)"
                    strokeWidth={0.5}
                    strokeDasharray="2 2"
                  />
                );
              })
            )}
            {/* Outer bin outline */}
            <rect
              x={-(gx * 42 - 0.5) / 2}
              y={-(gy * 42 - 0.5) / 2}
              width={gx * 42 - 0.5}
              height={gy * 42 - 0.5}
              rx={3.75}
              fill="none"
              stroke="rgba(245,158,11,0.55)"
              strokeWidth={0.9}
            />
          </g>

          {/* Tools */}
          {tools.map((tool) => {
            const isSel = tool.id === activeTool?.id;
            const ptsStr = tool.polygonMm
              .map((p) => {
                const tp = transformPt(p, tool.rotationDeg, tool.mirrorX);
                return `${(tp.x + tool.offsetX).toFixed(2)},${(-(tp.y + tool.offsetY)).toFixed(2)}`;
              })
              .join(' ');
            return (
              <g key={tool.id}>
                <polygon
                  points={ptsStr}
                  fill={isSel ? 'rgba(245,158,11,0.34)' : 'rgba(168,162,158,0.22)'}
                  stroke={isSel ? '#f59e0b' : '#a8a29e'}
                  strokeWidth={isSel ? 1.1 : 0.7}
                  onPointerDown={(e) => {
                    if (editNotches) return;
                    e.stopPropagation();
                    setSelectedId(tool.id);
                    const pt = clientToWorldMm(e.clientX, e.clientY);
                    setDragState({
                      kind: 'tool',
                      toolId: tool.id,
                      startX: pt.x,
                      startY: pt.y,
                      origOx: tool.offsetX,
                      origOy: tool.offsetY,
                    });
                  }}
                />
                {/* Label preview at centroid */}
                <text
                  x={tool.offsetX}
                  y={-tool.offsetY}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill={isSel ? '#fef3c7' : '#d6d3d1'}
                  fontSize={5.2}
                  fontFamily="monospace"
                  fontWeight={700}
                  pointerEvents="none"
                >
                  {tool.toolLabel?.trim() || tool.name}
                </text>

                {/* Finger notches (draggable & deletable!) */}
                {showFingerNotches &&
                  tool.fingerNotches.map((n, nIdx) => {
                    const tn = transformPt({ x: n.x, y: n.y }, tool.rotationDeg, tool.mirrorX);
                    const nx = tn.x + tool.offsetX;
                    const ny = -(tn.y + tool.offsetY);
                    return (
                      <circle
                        key={nIdx}
                        cx={nx}
                        cy={ny}
                        r={n.radius}
                        fill="rgba(56,189,248,0.18)"
                        stroke="#38bdf8"
                        strokeWidth={0.85}
                        className="cursor-move"
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          setSelectedId(tool.id);
                          setDragState({ kind: 'notch', toolId: tool.id, notchIdx: nIdx });
                        }}
                        onContextMenu={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          onChangeTools(
                            tools.map((x) =>
                              x.id === tool.id
                                ? { ...x, fingerNotches: x.fingerNotches.filter((_, idx) => idx !== nIdx) }
                                : x
                            )
                          );
                        }}
                      />
                    );
                  })}
              </g>
            );
          })}
        </svg>

        {editNotches && activeTool && activeTool.fingerNotches.length > 0 && (
          <button
            onClick={() =>
              onChangeTools(tools.map((x) => (x.id === activeTool.id ? { ...x, fingerNotches: [] } : x)))
            }
            className="absolute right-2 top-2 flex items-center gap-1 rounded bg-red-950/90 border border-red-700/70 px-2 py-1 text-[10px] text-red-200 hover:bg-red-900 cursor-pointer"
          >
            <Trash2 className="h-3 w-3" />
            {lang === 'es' ? 'Borrar rebajes de esta pieza' : 'Clear scoops on selected'}
          </button>
        )}
      </div>

      <p className="text-[10px] text-stone-400">{t.layoutHelp}</p>
    </div>
  );
}
