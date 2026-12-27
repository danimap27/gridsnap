import { useEffect, useRef, useState } from 'react';
import { Camera, CheckCircle2, Smartphone, X } from 'lucide-react';
import { detectArucoMarkers } from '../lib/aruco';
import { Lang } from '../lib/types';
import { STRINGS } from '../lib/i18n';

interface Props {
  lang: Lang;
  onCaptureCanvas: (canvas: HTMLCanvasElement) => void;
  onFallbackFile?: (file: File) => void;
  onClose: () => void;
}

export function LiveCameraModal({ lang, onCaptureCanvas, onFallbackFile, onClose }: Props) {
  const t = STRINGS[lang];
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const nativeCamRef = useRef<HTMLInputElement>(null);
  const [err, setErr] = useState('');
  const [markersFound, setMarkersFound] = useState(0);
  const [tilt, setTilt] = useState<{ beta: number; gamma: number } | null>(null);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let timer = 0;

    const start = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
          audio: false,
        });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        // Live ArUco preview probe every 400 ms on scaled frame
        const probe = document.createElement('canvas');
        const pctx = probe.getContext('2d')!;
        timer = window.setInterval(() => {
          const v = videoRef.current;
          const ov = overlayRef.current;
          if (!v || !ov || v.videoWidth < 100) return;
          const s = Math.min(1, 640 / Math.max(v.videoWidth, v.videoHeight));
          probe.width = Math.round(v.videoWidth * s);
          probe.height = Math.round(v.videoHeight * s);
          pctx.drawImage(v, 0, 0, probe.width, probe.height);
          const found = detectArucoMarkers(pctx.getImageData(0, 0, probe.width, probe.height));
          setMarkersFound(found.length);

          ov.width = probe.width;
          ov.height = probe.height;
          const octx = ov.getContext('2d')!;
          octx.clearRect(0, 0, ov.width, ov.height);
          octx.strokeStyle = '#10b981';
          octx.lineWidth = 3;
          for (const mk of found) {
            octx.beginPath();
            mk.corners.forEach((c, idx) => (idx === 0 ? octx.moveTo(c.x, c.y) : octx.lineTo(c.x, c.y)));
            octx.closePath();
            octx.stroke();
          }
        }, 420);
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
      window.clearInterval(timer);
      window.removeEventListener('deviceorientation', onOrient);
      stream?.getTracks().forEach((tr) => tr.stop());
    };
  }, [t.camStartErr]);

  const tiltDeg = tilt ? Math.hypot(tilt.beta, tilt.gamma) : null;
  const isLevel = tiltDeg === null || tiltDeg <= 4.0;

  const handleSnap = () => {
    const v = videoRef.current;
    if (!v || v.videoWidth < 50) return;
    const c = document.createElement('canvas');
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext('2d')!.drawImage(v, 0, 0, c.width, c.height);
    onCaptureCanvas(c);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-xs">
      <div className="flex w-full max-w-2xl flex-col gap-3 rounded-2xl border border-stone-700 bg-stone-900 p-4 shadow-2xl">
        <div className="flex items-center justify-between">
          <h3 className="flex items-center gap-2 text-sm font-bold text-stone-100">
            <Camera className="h-4 w-4 text-amber-400" />
            {t.camTitle}
          </h3>
          <button onClick={onClose} className="rounded-lg p-1.5 text-stone-400 hover:bg-stone-800 cursor-pointer">
            <X className="h-4 w-4" />
          </button>
        </div>

        {err ? (
          <div className="rounded-xl border border-red-800/70 bg-red-950/50 p-4 text-xs text-red-200">{err}</div>
        ) : (
          <div className="relative overflow-hidden rounded-xl bg-black">
            <video ref={videoRef} playsInline muted className="max-h-[60vh] w-full object-contain" />
            <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full object-contain" />

            {/* Live HUD Badges */}
            <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap gap-2 text-[11px] font-mono">
              <span
                className={`flex items-center gap-1 rounded-md px-2 py-1 border ${
                  markersFound >= 3
                    ? 'bg-emerald-950/90 border-emerald-500/70 text-emerald-200'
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
                className={`h-14 w-14 rounded-full border-2 ${
                  isLevel ? 'border-emerald-400/70' : 'border-amber-400/60'
                }`}
              />
            </div>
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
                onClick={handleSnap}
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
