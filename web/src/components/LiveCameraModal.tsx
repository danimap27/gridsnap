import { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, CheckCircle2, Smartphone, Sparkles, X } from 'lucide-react';
import { DetectedMarker, detectArucoMarkers } from '../lib/aruco';
import { Lang, Point2D } from '../lib/types';
import { STRINGS } from '../lib/i18n';

interface Props {
  lang: Lang;
  onCaptureCanvas: (canvas: HTMLCanvasElement) => void;
  onFallbackFile?: (file: File) => void;
  onClose: () => void;
}

const REQUIRED_STABLE_FRAMES = 2; // ~0.25s instant scanner lock once 4/4 markers are framed!
const PROBE_INTERVAL_MS = 90;

/** Distance in degrees from horizontal (handles both 0° and ±180° wraparound cleanly on Android/iOS). */
function computeFlatTiltDeg(beta: number, gamma: number): number {
  const b = Math.abs(beta);
  const g = Math.abs(gamma);
  const normB = Math.min(b, Math.abs(180 - b));
  const normG = Math.min(g, Math.abs(180 - g));
  return Math.hypot(normB, normG);
}

function markerCenter(m: DetectedMarker): Point2D {
  return {
    x: (m.corners[0].x + m.corners[1].x + m.corners[2].x + m.corners[3].x) / 4,
    y: (m.corners[0].y + m.corners[1].y + m.corners[2].y + m.corners[3].y) / 4,
  };
}

/**
 * Validates that all 4 ArUco markers (0,1,2,3) form a clean, unclipped, reasonably square
 * overhead quad so auto-capture only fires when the sheet is genuinely well framed.
 */
function validateFourMarkersGeometry(
  found: DetectedMarker[],
  w: number,
  h: number
): { valid: boolean; ordered?: [DetectedMarker, DetectedMarker, DetectedMarker, DetectedMarker]; centers?: Point2D[]; hintEs?: string; hintEn?: string } {
  if (found.length < 4) {
    return {
      valid: false,
      hintEs: `Enfoca los 4 cuadrados negros (${found.length}/4)`,
      hintEn: `Frame all 4 corner markers (${found.length}/4)`,
    };
  }
  const byId = new Map<number, DetectedMarker>();
  for (const m of found) byId.set(m.id, m);
  const m0 = byId.get(0), m1 = byId.get(1), m2 = byId.get(2), m3 = byId.get(3);
  if (!m0 || !m1 || !m2 || !m3) {
    return {
      valid: false,
      hintEs: 'Faltan marcadores distintos (0, 1, 2, 3)',
      hintEn: 'Waiting for all 4 distinct markers',
    };
  }

  const ordered: [DetectedMarker, DetectedMarker, DetectedMarker, DetectedMarker] = [m0, m1, m2, m3];
  const centers = ordered.map(markerCenter);

  // 1. Safe border margin check (markers not cut off at frame edge)
  const padX = w * 0.015;
  const padY = h * 0.015;
  for (const m of ordered) {
    for (const pt of m.corners) {
      if (pt.x < padX || pt.x > w - padX || pt.y < padY || pt.y > h - padY) {
        return {
          valid: false,
          ordered,
          centers,
          hintEs: 'Aléjate un poco: un cuadrado toca el borde',
          hintEn: 'Move back slightly: a marker is near the edge',
        };
      }
    }
  }

  // 2. Convexity check (all 4 cross products must share the same sign)
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = centers[i];
    const b = centers[(i + 1) % 4];
    const c = centers[(i + 2) % 4];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 10) return { valid: false, ordered, centers };
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return { valid: false, ordered, centers };
  }

  // 3. Reasonable scale & overhead perspective ratio check (not tiny, not extreme side angle)
  const topLen = Math.hypot(centers[1].x - centers[0].x, centers[1].y - centers[0].y);
  const botLen = Math.hypot(centers[2].x - centers[3].x, centers[2].y - centers[3].y);
  const leftLen = Math.hypot(centers[3].x - centers[0].x, centers[3].y - centers[0].y);
  const rightLen = Math.hypot(centers[2].x - centers[1].x, centers[2].y - centers[1].y);

  const minSpan = Math.min(w, h) * 0.28;
  if (Math.min(topLen, botLen, leftLen, rightLen) < minSpan) {
    return {
      valid: false,
      ordered,
      centers,
      hintEs: 'Acerca un poco más el móvil a la hoja',
      hintEn: 'Move phone slightly closer to the sheet',
    };
  }

  const ratioTB = topLen / Math.max(1, botLen);
  const ratioLR = leftLen / Math.max(1, rightLen);
  if (ratioTB < 0.64 || ratioTB > 1.56 || ratioLR < 0.64 || ratioLR > 1.56) {
    return {
      valid: false,
      ordered,
      centers,
      hintEs: 'Coloca el móvil más paralelo a la hoja',
      hintEn: 'Hold phone more parallel to the sheet',
    };
  }

  return { valid: true, ordered, centers };
}

export function LiveCameraModal({ lang, onCaptureCanvas, onFallbackFile, onClose }: Props) {
  const t = STRINGS[lang];
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const nativeCamRef = useRef<HTMLInputElement>(null);

  const [err, setErr] = useState('');
  const [autoCapture, setAutoCapture] = useState(true);
  const [markersFound, setMarkersFound] = useState(0);
  const [stableCount, setStableCount] = useState(0);
  const [guideHint, setGuideHint] = useState('');
  const [flashActive, setFlashActive] = useState(false);
  const [tilt, setTilt] = useState<{ beta: number; gamma: number } | null>(null);

  const autoCaptureRef = useRef(autoCapture);
  autoCaptureRef.current = autoCapture;
  const tiltRef = useRef<{ beta: number; gamma: number } | null>(null);
  tiltRef.current = tilt;
  const capturedRef = useRef(false);
  const prevCentersRef = useRef<Point2D[] | null>(null);
  const stableRef = useRef(0);
  const validStreakRef = useRef(0);

  const triggerCapture = useCallback(() => {
    if (capturedRef.current) return;
    const v = videoRef.current;
    if (!v || v.videoWidth < 50) return;
    capturedRef.current = true;
    try {
      const ua = (navigator as Navigator & { userActivation?: { hasBeenActive?: boolean } }).userActivation;
      if (!ua || ua.hasBeenActive) navigator.vibrate?.(45);
    } catch {
      // ignore
    }
    setFlashActive(true);
    const c = document.createElement('canvas');
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext('2d')!.drawImage(v, 0, 0, c.width, c.height);
    window.setTimeout(() => {
      onCaptureCanvas(c);
    }, 35);
  }, [onCaptureCanvas]);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let timer = 0;
    let stopped = false;

    const start = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
          audio: false,
        });
        // Enable continuous autofocus where supported (Android Chrome/Brave) so ArUco snaps crisp fast
        try {
          const track = stream.getVideoTracks()[0];
          const caps = track?.getCapabilities?.() as { focusMode?: string[] } | undefined;
          if (caps?.focusMode?.includes('continuous')) {
            await track.applyConstraints({ advanced: [{ focusMode: 'continuous' } as MediaTrackConstraintSet] });
          }
        } catch {
          // optional browser hint
        }
        if (stopped) {
          stream.getTracks().forEach((tr) => tr.stop());
          return;
        }
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }

        // Fast zero-GC non-overlapping ArUco + stability probe every 90 ms (locks & shoots in ~0.25 s!)
        const probe = document.createElement('canvas');
        const pctx = probe.getContext('2d', { willReadFrequently: true })!;
        const tick = () => {
          if (stopped || capturedRef.current) return;
          const v = videoRef.current;
          const ov = overlayRef.current;
          if (!v || !ov || v.videoWidth < 100) {
            timer = window.setTimeout(tick, PROBE_INTERVAL_MS);
            return;
          }

          const s = Math.min(1, 960 / Math.max(v.videoWidth, v.videoHeight));
          const pw = Math.round(v.videoWidth * s);
          const ph = Math.round(v.videoHeight * s);
          if (probe.width !== pw || probe.height !== ph) {
            probe.width = pw;
            probe.height = ph;
          }
          pctx.drawImage(v, 0, 0, pw, ph);
          const found = detectArucoMarkers(pctx.getImageData(0, 0, pw, ph), { maxDim: 960, liveFast: true });
          setMarkersFound(found.length);

          const check = validateFourMarkersGeometry(found, pw, ph);

          // Draw live AR overlay (reuse backing store if dims unchanged)
          if (ov.width !== pw || ov.height !== ph) {
            ov.width = pw;
            ov.height = ph;
          }
          const octx = ov.getContext('2d')!;
          octx.clearRect(0, 0, ov.width, ov.height);

          // Draw outer sheet quad when all 4 markers are visible
          if (check.ordered) {
            const [m0, m1, m2, m3] = check.ordered;
            octx.save();
            octx.beginPath();
            octx.moveTo(m0.corners[0].x, m0.corners[0].y);
            octx.lineTo(m1.corners[1].x, m1.corners[1].y);
            octx.lineTo(m2.corners[2].x, m2.corners[2].y);
            octx.lineTo(m3.corners[3].x, m3.corners[3].y);
            octx.closePath();
            octx.fillStyle = check.valid ? 'rgba(16, 185, 129, 0.12)' : 'rgba(245, 158, 11, 0.08)';
            octx.fill();
            octx.strokeStyle = check.valid ? '#10b981' : '#f59e0b';
            octx.lineWidth = 3;
            octx.stroke();
            octx.restore();
          }

          // Draw each detected ArUco square
          octx.lineWidth = 3;
          for (const mk of found) {
            octx.strokeStyle = check.valid ? '#34d399' : '#f59e0b';
            octx.beginPath();
            mk.corners.forEach((c, idx) => (idx === 0 ? octx.moveTo(c.x, c.y) : octx.lineTo(c.x, c.y)));
            octx.closePath();
            octx.stroke();
          }

          // Normalized flat tilt: ArUco perspective ratio already guards framing; only block extreme >32° angles!
          const curTilt = tiltRef.current ? computeFlatTiltDeg(tiltRef.current.beta, tiltRef.current.gamma) : null;
          const tiltOk = curTilt === null || curTilt <= 32;

          if (check.valid && check.centers) {
            if (!tiltOk) {
              stableRef.current = 0;
              validStreakRef.current = 0;
              setStableCount(0);
              setGuideHint(lang === 'es' ? 'Pon el móvil un poco más paralelo' : 'Hold phone slightly flatter');
              prevCentersRef.current = check.centers;
              timer = window.setTimeout(tick, PROBE_INTERVAL_MS);
              return;
            }
            validStreakRef.current += 1;
            const prev = prevCentersRef.current;
            let maxDrift = 0;
            if (prev && prev.length === 4) {
              maxDrift = Math.max(
                ...check.centers.map((c, i) => Math.hypot(c.x - prev[i].x, c.y - prev[i].y))
              );
            }
            prevCentersRef.current = check.centers;

            // 26 px drift tolerance at 960 px (~2.7% frame) OR 4 consecutive valid 4/4 frames with mild drift (<= 40 px)
            const steady = maxDrift <= 26 || (validStreakRef.current >= 4 && maxDrift <= 40);

            if (steady) {
              stableRef.current += 1;
              setStableCount(stableRef.current);
              if (autoCaptureRef.current) {
                setGuideHint(
                  lang === 'es'
                    ? `¡4/4 listos! Disparando (${Math.min(100, Math.round((stableRef.current / REQUIRED_STABLE_FRAMES) * 100))}%)`
                    : `4/4 locked! Shooting (${Math.min(100, Math.round((stableRef.current / REQUIRED_STABLE_FRAMES) * 100))}%)`
                );
                if (stableRef.current >= REQUIRED_STABLE_FRAMES) {
                  triggerCapture();
                  return;
                }
              } else {
                setGuideHint(lang === 'es' ? '¡4/4 listos! Pulsa Capturar' : '4/4 ready! Tap Capture');
              }
            } else {
              stableRef.current = Math.max(1, stableRef.current);
              setStableCount(stableRef.current);
              setGuideHint(lang === 'es' ? 'Un instante quieto...' : 'Hold still a moment...');
            }
          } else {
            // Graceful decay on 1 single flickered frame (3/4) so hand autofocus hunting never resets everything to 0!
            validStreakRef.current = found.length === 3 ? Math.max(0, validStreakRef.current - 1) : 0;
            stableRef.current = found.length === 3 ? Math.max(0, stableRef.current - 1) : 0;
            if (found.length < 3) prevCentersRef.current = null;
            setStableCount(stableRef.current);
            setGuideHint(lang === 'es' ? (check.hintEs ?? '') : (check.hintEn ?? ''));
          }
          timer = window.setTimeout(tick, PROBE_INTERVAL_MS);
        };
        timer = window.setTimeout(tick, 60);
      } catch {
        setErr(t.camStartErr);
      }
    };
    start();

    const onOrient = (ev: DeviceOrientationEvent) => {
      if (ev.beta !== null && ev.gamma !== null) {
        setTilt({ beta: ev.beta, gamma: ev.gamma });
      }
    };
    window.addEventListener('deviceorientation', onOrient);

    return () => {
      stopped = true;
      window.clearTimeout(timer);
      window.removeEventListener('deviceorientation', onOrient);
      stream?.getTracks().forEach((tr) => tr.stop());
    };
  }, [lang, t.camStartErr, triggerCapture]);

  const tiltDeg = tilt ? computeFlatTiltDeg(tilt.beta, tilt.gamma) : null;
  const isLevel = tiltDeg === null || tiltDeg <= 15.0;
  const lockPct = Math.min(100, Math.round((stableCount / REQUIRED_STABLE_FRAMES) * 100));

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-3 sm:p-4 backdrop-blur-xs">
      <div className="flex w-full max-w-2xl flex-col gap-3 rounded-2xl border border-stone-700 bg-stone-900 p-3.5 sm:p-4 shadow-2xl">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-sm font-bold text-stone-100">
            <Camera className="h-4 w-4 text-amber-400" />
            {t.camTitle}
          </h3>
          <div className="flex items-center gap-2">
            <label className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-950/50 px-2.5 py-1 text-[11px] font-medium text-emerald-200 cursor-pointer">
              <input
                type="checkbox"
                checked={autoCapture}
                onChange={(e) => setAutoCapture(e.target.checked)}
              />
              <Sparkles className="h-3 w-3 text-emerald-400" />
              <span>{lang === 'es' ? 'Auto-disparo (4/4)' : 'Auto-shoot (4/4)'}</span>
            </label>
            <button onClick={onClose} className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-800 cursor-pointer">
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {err ? (
          <div className="rounded-xl border border-red-800/70 bg-red-950/50 p-4 text-xs text-red-200">{err}</div>
        ) : (
          <div className="relative overflow-hidden rounded-xl bg-black">
            <video
              ref={videoRef}
              playsInline
              muted
              onClick={triggerCapture}
              className="max-h-[60vh] w-full object-contain cursor-pointer"
            />
            <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full object-contain" />

            {/* White shutter blink on auto-capture */}
            {flashActive && <div className="pointer-events-none absolute inset-0 bg-white/80 transition-opacity" />}

            {/* Live HUD Badges */}
            <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap gap-2 text-[11px] font-mono">
              <span
                className={`flex items-center gap-1 rounded-md px-2 py-1 border ${
                  markersFound === 4
                    ? 'bg-emerald-950/90 border-emerald-400 text-emerald-200 font-semibold'
                    : markersFound >= 3
                    ? 'bg-amber-950/90 border-amber-500/70 text-amber-200'
                    : 'bg-stone-950/85 border-stone-700 text-stone-300'
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {markersFound}/4 ArUco
              </span>
              {tiltDeg !== null && (
                <span
                  className={`rounded-md px-2 py-1 border ${
                    isLevel
                      ? 'bg-emerald-950/90 border-emerald-500/70 text-emerald-200'
                      : 'bg-amber-950/90 border-amber-500/70 text-amber-200'
                  }`}
                >
                  {isLevel ? `${t.camLevelOk} (${tiltDeg.toFixed(1)}°)` : `${t.camLevelTilt} (${tiltDeg.toFixed(1)}°)`}
                </span>
              )}
            </div>

            {/* Center spirit level ring */}
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div
                className={`h-14 w-14 rounded-full border-2 transition-colors ${
                  stableCount >= 2 ? 'border-emerald-400 scale-105' : isLevel ? 'border-emerald-400/60' : 'border-amber-400/60'
                }`}
              />
            </div>

            {/* Bottom Live Auto-Capture Guidance + Progress Bar */}
            {guideHint && (
              <div className="pointer-events-none absolute bottom-3 left-1/2 w-[90%] max-w-sm -translate-x-1/2 rounded-xl border border-stone-700/80 bg-stone-950/90 px-3 py-2 text-center shadow-xl">
                <div className={`text-xs font-medium ${stableCount >= 2 ? 'text-emerald-300' : 'text-stone-200'}`}>
                  {guideHint}
                </div>
                {autoCapture && stableCount > 0 && (
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-stone-800">
                    <div
                      className="h-full bg-emerald-400 transition-all duration-200"
                      style={{ width: `${lockPct}%` }}
                    />
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2">
          {onFallbackFile && (
            <>
              <input
                ref={nativeCamRef}
                type="file"
                accept="image/*"
                capture="environment"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onFallbackFile(f);
                }}
              />
              <button
                onClick={() => nativeCamRef.current?.click()}
                className="flex items-center gap-1.5 rounded-lg border border-stone-700 bg-stone-950 px-3 py-2 text-xs text-stone-200 hover:border-amber-500 cursor-pointer"
              >
                <Smartphone className="h-3.5 w-3.5 text-amber-400" />
                {lang === 'es' ? 'Cámara nativa / Galería' : 'Native Camera / Gallery'}
              </button>
            </>
          )}
          <div className="ml-auto flex gap-2">
            <button
              onClick={onClose}
              className="rounded-lg border border-stone-700 bg-stone-950 px-3 py-2 text-xs text-stone-300 cursor-pointer"
            >
              {t.cancel}
            </button>
            {!err && (
              <button
                onClick={triggerCapture}
                className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-5 py-2 text-xs font-bold text-stone-950 hover:bg-amber-400 cursor-pointer"
              >
                <Camera className="h-4 w-4" />
                {t.camShoot}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
