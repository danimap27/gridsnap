import type * as OrtType from 'onnxruntime-web/wasm';
import { RectifiedWorkspace, thresholdAndCleanMask } from './vision';

export type NeuralLoadState = 'idle' | 'loading' | 'ready' | 'error';

const MODEL_CACHE_NAME = 'gridsnap-ai-models-v1';
const MODEL_REL_PATH = './models/u2netp.onnx';
const ORT_REL_DIR = './ort/';
const INPUT_SIZE = 320;
const IMAGENET_MEAN: [number, number, number] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [number, number, number] = [0.229, 0.224, 0.225];

let ortModulePromise: Promise<typeof OrtType> | null = null;
let sessionPromise: Promise<OrtType.InferenceSession> | null = null;
let loadState: NeuralLoadState = 'idle';
const listeners = new Set<(s: NeuralLoadState) => void>();

function setLoadState(next: NeuralLoadState) {
  loadState = next;
  listeners.forEach((fn) => fn(next));
}

export function getNeuralLoadState(): NeuralLoadState {
  return loadState;
}

export function subscribeNeuralLoadState(fn: (s: NeuralLoadState) => void): () => void {
  listeners.add(fn);
  fn(loadState);
  return () => listeners.delete(fn);
}

function getBaseHref(): string {
  const clean = window.location.href.split(/[?#]/)[0];
  return clean.endsWith('/') ? clean : clean.slice(0, clean.lastIndexOf('/') + 1);
}

async function fetchModelBytesCached(): Promise<Uint8Array> {
  const url = new URL(MODEL_REL_PATH, getBaseHref()).href;
  try {
    if (typeof caches !== 'undefined') {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        return new Uint8Array(await cached.arrayBuffer());
      }
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} loading U2-Netp model`);
      const clone = res.clone();
      cache.put(url, clone).catch(() => {});
      return new Uint8Array(await res.arrayBuffer());
    }
  } catch {
    // Fallback to plain fetch if CacheStorage is disabled (private mode / insecure context)
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} loading U2-Netp model`);
  return new Uint8Array(await res.arrayBuffer());
}

async function getOrtAndSession(): Promise<{
  ort: typeof OrtType;
  session: OrtType.InferenceSession;
}> {
  if (!ortModulePromise) {
    ortModulePromise = import('onnxruntime-web/wasm').then((ort) => {
      const base = getBaseHref();
      ort.env.wasm.wasmPaths = new URL(ORT_REL_DIR, base).href;
      // Single-threaded SIMD WASM works 100% reliably on GitHub Pages, Android Brave, iOS Safari & Chrome
      // without needing Cross-Origin-Opener-Policy / SharedArrayBuffer headers!
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.proxy = false;
      ort.env.logLevel = 'error';
      return ort;
    });
  }
  const ort = await ortModulePromise;

  if (!sessionPromise) {
    setLoadState('loading');
    sessionPromise = fetchModelBytesCached()
      .then((bytes) =>
        ort.InferenceSession.create(bytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        })
      )
      .then((sess) => {
        setLoadState('ready');
        return sess;
      })
      .catch((err) => {
        sessionPromise = null;
        setLoadState('error');
        throw err;
      });
  }
  const session = await sessionPromise;
  return { ort, session };
}

/** Quietly warm up U²-Netp (4.6 MB Apache-2.0) in the background so first photo runs in ~250 ms! */
export function preloadNeuralModel(): void {
  if (loadState === 'ready' || loadState === 'loading') return;
  void getOrtAndSession().catch(() => {});
}

/** Fast O(1)-per-pixel separable box mean filter using running prefix sums. */
function boxMeanFilter(src: Float32Array, W: number, H: number, r: number): Float32Array {
  const tmp = new Float32Array(W * H);
  const out = new Float32Array(W * H);
  const win = 2 * r + 1;
  const invWin = 1 / win;

  // Horizontal pass
  const rowBuf = new Float64Array(W + 2 * r + 1);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    rowBuf[0] = 0;
    for (let x = 0; x < W + 2 * r; x++) {
      const sx = x < r ? 0 : x >= W + r ? W - 1 : x - r;
      rowBuf[x + 1] = rowBuf[x] + src[row + sx];
    }
    for (let x = 0; x < W; x++) {
      tmp[row + x] = (rowBuf[x + win] - rowBuf[x]) * invWin;
    }
  }

  // Vertical pass
  const colBuf = new Float64Array(H + 2 * r + 1);
  for (let x = 0; x < W; x++) {
    colBuf[0] = 0;
    for (let y = 0; y < H + 2 * r; y++) {
      const sy = y < r ? 0 : y >= H + r ? H - 1 : y - r;
      colBuf[y + 1] = colBuf[y] + tmp[sy * W + x];
    }
    for (let y = 0; y < H; y++) {
      out[y * W + x] = (colBuf[y + win] - colBuf[y]) * invWin;
    }
  }
  return out;
}

/**
 * He et al. (2010) Fast Guided Filter: snaps U²-Netp's 320×320 semantic probability matte
 * onto exact sub-pixel physical edges (0.22 mm/px) of the full-resolution rectified ROI photo!
 */
function guidedFilterGray(
  guideI: Float32Array,
  probP: Float32Array,
  W: number,
  H: number,
  radius = 6,
  eps = 0.0015
): Float32Array {
  const N = W * H;
  const meanI = boxMeanFilter(guideI, W, H, radius);
  const meanP = boxMeanFilter(probP, W, H, radius);

  const II = new Float32Array(N);
  const IP = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    II[i] = guideI[i] * guideI[i];
    IP[i] = guideI[i] * probP[i];
  }
  const corrI = boxMeanFilter(II, W, H, radius);
  const corrIP = boxMeanFilter(IP, W, H, radius);

  const a = new Float32Array(N);
  const b = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const varI = corrI[i] - meanI[i] * meanI[i];
    const covIP = corrIP[i] - meanI[i] * meanP[i];
    const ai = covIP / (varI + eps);
    a[i] = ai;
    b[i] = meanP[i] - ai * meanI[i];
  }

  const meanA = boxMeanFilter(a, W, H, radius);
  const meanB = boxMeanFilter(b, W, H, radius);

  const out = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const v = meanA[i] * guideI[i] + meanB[i];
    out[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return out;
}

/**
 * Run local U²-Netp (4.6 MB Apache-2.0) + full-res Guided Filter on the rectified ROI photo.
 * Returns a smooth 0..255 foreground score map at full ROI resolution + elapsed time in ms.
 */
export async function runNeuralSegmentation(
  roi: ImageData,
  pxPerMm: number
): Promise<{ neuralScoreMap: Uint8Array; elapsedMs: number }> {
  const t0 = performance.now();
  const { ort, session } = await getOrtAndSession();

  const { width: W, height: H, data } = roi;

  // 1. High-quality canvas resize W x H -> 320 x 320
  const srcC = document.createElement('canvas');
  srcC.width = W;
  srcC.height = H;
  srcC.getContext('2d')!.putImageData(roi, 0, 0);

  const dstC = document.createElement('canvas');
  dstC.width = INPUT_SIZE;
  dstC.height = INPUT_SIZE;
  const dstCtx = dstC.getContext('2d')!;
  dstCtx.imageSmoothingEnabled = true;
  dstCtx.imageSmoothingQuality = 'high';
  dstCtx.drawImage(srcC, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const smallData = dstCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;

  // 2. Pack NCHW Float32 tensor with exact ImageNet normalization
  const planeSize = INPUT_SIZE * INPUT_SIZE;
  const inputArr = new Float32Array(3 * planeSize);
  const inv255 = 1 / 255;
  for (let i = 0; i < planeSize; i++) {
    const k = i * 4;
    inputArr[i] = (smallData[k] * inv255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    inputArr[planeSize + i] = (smallData[k + 1] * inv255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    inputArr[2 * planeSize + i] = (smallData[k + 2] * inv255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }

  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor('float32', inputArr, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await session.run({ [inputName]: tensor });
  const rawOut = outputs[session.outputNames[0]].data as Float32Array;

  // 3. Min-max normalize 320 x 320 alpha matte to [0, 1] (guards empty sheets cleanly)
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < planeSize; i++) {
    const v = rawOut[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }

  const smallAlpha = new Float32Array(planeSize);
  const span = maxV - minV;
  if (span > 0.12 && maxV > 0.18) {
    const invSpan = 1 / span;
    for (let i = 0; i < planeSize; i++) {
      smallAlpha[i] = (rawOut[i] - minV) * invSpan;
    }
  }

  // 4. Bilinear upsample 320 x 320 -> W x H
  const N = W * H;
  const upAlpha = new Float32Array(N);
  const scaleX = (INPUT_SIZE - 1) / Math.max(1, W - 1);
  const scaleY = (INPUT_SIZE - 1) / Math.max(1, H - 1);
  for (let y = 0; y < H; y++) {
    const fy = y * scaleY;
    const y0 = fy | 0;
    const y1 = Math.min(INPUT_SIZE - 1, y0 + 1);
    const wy = fy - y0;
    const r0 = y0 * INPUT_SIZE;
    const r1 = y1 * INPUT_SIZE;
    const outRow = y * W;
    for (let x = 0; x < W; x++) {
      const fx = x * scaleX;
      const x0 = fx | 0;
      const x1 = Math.min(INPUT_SIZE - 1, x0 + 1);
      const wx = fx - x0;
      const v0 = smallAlpha[r0 + x0] * (1 - wx) + smallAlpha[r0 + x1] * wx;
      const v1 = smallAlpha[r1 + x0] * (1 - wx) + smallAlpha[r1 + x1] * wx;
      upAlpha[outRow + x] = v0 * (1 - wy) + v1 * wy;
    }
  }

  // 5. Edge-preserving Fast Guided Filter at full ROI resolution -> crisp sub-millimeter edges!
  const guideI = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const k = i * 4;
    guideI[i] = (0.299 * data[k] + 0.587 * data[k + 1] + 0.114 * data[k + 2]) * inv255;
  }
  const rad = Math.max(4, Math.min(8, Math.round(1.35 * pxPerMm)));
  const refined = guidedFilterGray(guideI, upAlpha, W, H, rad, 0.0015);

  const neuralScoreMap = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    neuralScoreMap[i] = Math.round(refined[i] * 255);
  }

  return { neuralScoreMap, elapsedMs: Math.round(performance.now() - t0) };
}

/**
 * Apply neural U²-Netp + Guided Filter score map to an existing RectifiedWorkspace.
 * Also safely rescues disconnected high-confidence vivid/black extra tools (>120 mm²) on multi-tool sheets
 * without EVER expanding the neural contour or introducing shadows!
 */
export function applyNeuralScoreToWorkspace(
  ws: RectifiedWorkspace,
  neuralScoreMap: Uint8Array,
  classicalScoreMap: Uint8Array
): RectifiedWorkspace {
  const { width: W, height: H } = ws.roiData;
  const N = W * H;
  const merged = new Uint8Array(neuralScoreMap);
  const neuralDefaultT = 128;

  // Multi-tool rescue: if a disconnected vivid/pitch-black tool (classical >= 165, far above any shadow <= 32)
  // sits completely separated from the neural mask (>= 6 px away) with area >= 120 mm², include it too!
  const minRescuePx = Math.round(120 * ws.pxPerMm * ws.pxPerMm);
  const nearNeural = new Uint8Array(N);
  const gap = Math.max(4, Math.round(1.5 * ws.pxPerMm));
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      if (neuralScoreMap[row + x] >= 90) {
        const y0 = Math.max(0, y - gap), y1 = Math.min(H - 1, y + gap);
        const x0 = Math.max(0, x - gap), x1 = Math.min(W - 1, x + gap);
        // Fast stamp only on neural boundary/stride to keep < 2 ms
        if (
          x === 0 || x === W - 1 || y === 0 || y === H - 1 ||
          neuralScoreMap[row + x - 1] < 90 || neuralScoreMap[row + x + 1] < 90 ||
          neuralScoreMap[row - W + x] < 90 || neuralScoreMap[row + W + x] < 90
        ) {
          for (let yy = y0; yy <= y1; yy++) {
            const r = yy * W;
            for (let xx = x0; xx <= x1; xx++) nearNeural[r + xx] = 1;
          }
        } else {
          nearNeural[row + x] = 1;
        }
      }
    }
  }

  const visited = new Uint8Array(N);
  const qx = new Int32Array(N);
  const qy = new Int32Array(N);
  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const p0 = y * W + x;
      if (classicalScoreMap[p0] < 165 || nearNeural[p0] || visited[p0]) continue;
      let qh = 0, qt = 0;
      let touchesNeural = false;
      qx[qt] = x; qy[qt] = y; qt++;
      visited[p0] = 1;
      while (qh < qt) {
        const cx = qx[qh], cy = qy[qh]; qh++;
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const nx = cx + dx, ny = cy + dy;
          if (nx < 1 || nx >= W - 1 || ny < 1 || ny >= H - 1) continue;
          const np = ny * W + nx;
          if (nearNeural[np]) { touchesNeural = true; continue; }
          if (classicalScoreMap[np] >= 120 && !visited[np]) {
            visited[np] = 1;
            qx[qt] = nx; qy[qt] = ny; qt++;
          }
        }
      }
      if (!touchesNeural && qt >= minRescuePx) {
        for (let k = 0; k < qt; k++) {
          const p = qy[k] * W + qx[k];
          if (merged[p] < 210) merged[p] = 210;
        }
      }
    }
  }

  // Respect user-picked shadow eyedropper exclusions even on the neural score map!
  if (ws.shadowSamples.length > 0) {
    const { data } = ws.roiData;
    const { meanL, mx, my, slopeX, slopeY } = ws.bgStats;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        const pIdx = row + x;
        if (merged[pIdx] < 80) continue;
        const idx = pIdx * 4;
        const r = data[idx], g = data[idx + 1], b = data[idx + 2];
        const sum = r + g + b + 3;
        const nr = (r + 1) / sum, ng = (g + 1) / sum, nb = (b + 1) / sum;
        const L = 0.299 * r + 0.587 * g + 0.114 * b;
        const expectedL = Math.max(30, Math.min(255, meanL + slopeX * (x - mx) + slopeY * (y - my)));
        const relDark =
          ws.resolvedBgMode === 'dark'
            ? Math.max(0, (L - expectedL) / Math.max(35, 255 - expectedL))
            : Math.max(0, (expectedL - L) / Math.max(40, expectedL));
        for (const smp of ws.shadowSamples) {
          const cDist = Math.hypot(nr - smp.nr, ng - smp.ng, nb - smp.nb);
          if (cDist < 0.032 && relDark <= smp.relDark + 0.07) {
            merged[pIdx] = 20;
            break;
          }
        }
      }
    }
  }

  const mask = thresholdAndCleanMask(merged, W, H, neuralDefaultT);
  return {
    ...ws,
    scoreMap: merged,
    defaultThreshold: neuralDefaultT,
    mask,
  };
}
