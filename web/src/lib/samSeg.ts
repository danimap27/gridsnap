import type * as OrtType from 'onnxruntime-web/wasm';
import { SamPoint } from './types';
import { getSharedOrt, guidedFilterGray } from './neuralSeg';

export type SamLoadState = 'idle' | 'downloading' | 'encoding' | 'ready' | 'error';

const SAM_CACHE_NAME = 'gridsnap-slimsam-v1';
const HF_BASE = 'https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx';
const ENC_URL = `${HF_BASE}/vision_encoder_quantized.onnx`; // 8.88 MB Apache-2.0
const DEC_URL = `${HF_BASE}/prompt_encoder_mask_decoder_quantized.onnx`; // 4.90 MB Apache-2.0

const SAM_MEAN: [number, number, number] = [123.675, 116.28, 103.53];
const SAM_STD: [number, number, number] = [58.395, 57.12, 57.375];
const SAM_IMG_SIZE = 1024;

let samSessionsPromise: Promise<{
  ort: typeof OrtType;
  encoder: OrtType.InferenceSession;
  decoder: OrtType.InferenceSession;
}> | null = null;

export interface SamEncodedImage {
  imageEmbeddings: OrtType.Tensor;
  imagePositionalEmbeddings: OrtType.Tensor;
  /** Resized (unpadded) width & height inside the 1024×1024 SAM input canvas */
  nw: number;
  nh: number;
  roiW: number;
  roiH: number;
  encodeMs: number;
}

export interface SamDecodeResult {
  samScoreMap: Uint8Array;
  selectedMaskIdx: 0 | 1 | 2;
  maskStats: { iou: number; areaPct: number }[];
  decodeMs: number;
}

async function fetchCachedBytes(url: string): Promise<Uint8Array> {
  try {
    if (typeof caches !== 'undefined') {
      const cache = await caches.open(SAM_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        return new Uint8Array(await cached.arrayBuffer());
      }
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching SlimSAM model`);
      cache.put(url, res.clone()).catch(() => {});
      return new Uint8Array(await res.arrayBuffer());
    }
  } catch {
    // Fallback to plain fetch
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching SlimSAM model`);
  return new Uint8Array(await res.arrayBuffer());
}

async function getSamSessions() {
  if (!samSessionsPromise) {
    samSessionsPromise = (async () => {
      const ort = await getSharedOrt();
      const [encBytes, decBytes] = await Promise.all([
        fetchCachedBytes(ENC_URL),
        fetchCachedBytes(DEC_URL),
      ]);
      const [encoder, decoder] = await Promise.all([
        ort.InferenceSession.create(encBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        }),
        ort.InferenceSession.create(decBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        }),
      ]);
      return { ort, encoder, decoder };
    })().catch((err) => {
      samSessionsPromise = null;
      throw err;
    });
  }
  return samSessionsPromise;
}

/**
 * Run SlimSAM-77 Vision Encoder ONCE per photo (~2.5s on CPU WASM).
 * Every subsequent user green (+)/red (-) finger tap decodes in ~80–150 ms!
 */
export async function encodeSamImage(roi: ImageData): Promise<SamEncodedImage> {
  const t0 = performance.now();
  const { ort, encoder } = await getSamSessions();

  const { width: ow, height: oh } = roi;
  const scale = SAM_IMG_SIZE / Math.max(ow, oh);
  const nw = Math.max(1, Math.round(ow * scale));
  const nh = Math.max(1, Math.round(oh * scale));

  const srcC = document.createElement('canvas');
  srcC.width = ow;
  srcC.height = oh;
  srcC.getContext('2d')!.putImageData(roi, 0, 0);

  const dstC = document.createElement('canvas');
  dstC.width = nw;
  dstC.height = nh;
  const dstCtx = dstC.getContext('2d')!;
  dstCtx.imageSmoothingEnabled = true;
  dstCtx.imageSmoothingQuality = 'high';
  dstCtx.drawImage(srcC, 0, 0, nw, nh);
  const resized = dstCtx.getImageData(0, 0, nw, nh).data;

  // Pack [1, 3, 1024, 1024] zero-padded bottom/right with exact SAM ImageNet normalization
  const plane = SAM_IMG_SIZE * SAM_IMG_SIZE;
  const pv = new Float32Array(3 * plane);
  for (let y = 0; y < nh; y++) {
    const srcRow = y * nw;
    const dstRow = y * SAM_IMG_SIZE;
    for (let x = 0; x < nw; x++) {
      const k = (srcRow + x) * 4;
      const d = dstRow + x;
      pv[d] = (resized[k] - SAM_MEAN[0]) / SAM_STD[0];
      pv[plane + d] = (resized[k + 1] - SAM_MEAN[1]) / SAM_STD[1];
      pv[2 * plane + d] = (resized[k + 2] - SAM_MEAN[2]) / SAM_STD[2];
    }
  }

  const tensor = new ort.Tensor('float32', pv, [1, 3, SAM_IMG_SIZE, SAM_IMG_SIZE]);
  const out = await encoder.run({ [encoder.inputNames[0]]: tensor });

  return {
    imageEmbeddings: out['image_embeddings'] ?? out[encoder.outputNames[0]],
    imagePositionalEmbeddings: out['image_positional_embeddings'] ?? out[encoder.outputNames[1]],
    nw,
    nh,
    roiW: ow,
    roiH: oh,
    encodeMs: Math.round(performance.now() - t0),
  };
}

/**
 * Interactive SlimSAM-77 Mask Decoder (~80-150 ms per tap!) + Full-Res Guided Filter!
 * Supports unlimited positive (+1 green) & negative (0 red) user points and 3 hierarchical mask granularities.
 */
export async function decodeSamPoints(
  encoded: SamEncodedImage,
  points: SamPoint[],
  roi: ImageData,
  pxPerMm: number,
  maskChoice: 'auto' | 0 | 1 | 2 = 'auto'
): Promise<SamDecodeResult> {
  if (points.length === 0) {
    return {
      samScoreMap: new Uint8Array(roi.width * roi.height),
      selectedMaskIdx: 0,
      maskStats: [
        { iou: 0, areaPct: 0 },
        { iou: 0, areaPct: 0 },
        { iou: 0, areaPct: 0 },
      ],
      decodeMs: 0,
    };
  }

  const t0 = performance.now();
  const { ort, decoder } = await getSamSessions();
  const { nw, nh, roiW, roiH } = encoded;
  const nPts = points.length;

  const ptCoords = new Float32Array(nPts * 2);
  const ptLabels = new BigInt64Array(nPts);
  for (let i = 0; i < nPts; i++) {
    ptCoords[i * 2] = (points[i].x / Math.max(1, roiW)) * nw;
    ptCoords[i * 2 + 1] = (points[i].y / Math.max(1, roiH)) * nh;
    ptLabels[i] = BigInt(points[i].label);
  }

  const feeds: Record<string, OrtType.Tensor> = {
    input_points: new ort.Tensor('float32', ptCoords, [1, 1, nPts, 2]),
    input_labels: new ort.Tensor('int64', ptLabels, [1, 1, nPts]),
    image_embeddings: encoded.imageEmbeddings,
    image_positional_embeddings: encoded.imagePositionalEmbeddings,
  };

  const out = await decoder.run(feeds);
  const iouArr = (out['iou_scores'] ?? out[decoder.outputNames[0]]).data as Float32Array;
  const masksArr = (out['pred_masks'] ?? out[decoder.outputNames[1]]).data as Float32Array;

  // Evaluate all 3 hierarchical SAM masks (0 = whole object, 1 = medium, 2 = fine subpart)
  const maskStride = 256 * 256;
  const vw = Math.max(1, Math.round(nw / 4));
  const vh = Math.max(1, Math.round(nh / 4));
  const validTotal = vw * vh;

  const maskStats: { iou: number; areaPct: number; score: number }[] = [];
  for (let k = 0; k < 3; k++) {
    const base = k * maskStride;
    let posPx = 0;
    for (let y = 0; y < vh; y++) {
      const r = base + y * 256;
      for (let x = 0; x < vw; x++) {
        if (masksArr[r + x] > 0) posPx++;
      }
    }
    const areaPct = (posPx / validTotal) * 100;
    const iou = Number(iouArr[k] ?? 0);

    // Check point agreement (how many + points are inside & - points are outside!)
    let agree = 0;
    for (const pt of points) {
      const mx = Math.min(vw - 1, Math.max(0, Math.round((pt.x / Math.max(1, roiW)) * (vw - 1))));
      const my = Math.min(vh - 1, Math.max(0, Math.round((pt.y / Math.max(1, roiH)) * (vh - 1))));
      const isIn = masksArr[base + my * 256 + mx] > 0;
      if ((pt.label === 1 && isIn) || (pt.label === 0 && !isIn)) agree++;
    }
    const agreeRatio = agree / nPts;
    // For tool organizers users almost always want the WHOLE tool (k=0) rather than a single blade/thumbstick!
    const sizeBonus = areaPct >= 1.5 && areaPct <= 75 ? (k === 0 ? 0.30 : k === 1 ? 0.10 : 0) : -0.4;
    maskStats.push({ iou, areaPct, score: iou * 0.45 + agreeRatio * 0.55 + sizeBonus });
  }

  let selectedMaskIdx: 0 | 1 | 2 = 0;
  if (maskChoice === 'auto') {
    let bestS = -Infinity;
    for (let k = 0; k < 3; k++) {
      if (maskStats[k].score > bestS) {
        bestS = maskStats[k].score;
        selectedMaskIdx = k as 0 | 1 | 2;
      }
    }
  } else {
    selectedMaskIdx = maskChoice;
  }

  // Convert selected 256×256 logits (cropped to vw x vh) via sigmoid -> upsample to full W x H
  const { width: W, height: H, data } = roi;
  const N = W * H;
  const base = selectedMaskIdx * maskStride;
  const probSmall = new Float32Array(vw * vh);
  for (let y = 0; y < vh; y++) {
    const srcR = base + y * 256;
    const dstR = y * vw;
    for (let x = 0; x < vw; x++) {
      const logit = masksArr[srcR + x];
      const clamped = logit < -12 ? -12 : logit > 12 ? 12 : logit;
      probSmall[dstR + x] = 1 / (1 + Math.exp(-clamped));
    }
  }

  const upProb = new Float32Array(N);
  const scaleX = (vw - 1) / Math.max(1, W - 1);
  const scaleY = (vh - 1) / Math.max(1, H - 1);
  for (let y = 0; y < H; y++) {
    const fy = y * scaleY;
    const y0 = fy | 0;
    const y1 = Math.min(vh - 1, y0 + 1);
    const wy = fy - y0;
    const r0 = y0 * vw;
    const r1 = y1 * vw;
    const outRow = y * W;
    for (let x = 0; x < W; x++) {
      const fx = x * scaleX;
      const x0 = fx | 0;
      const x1 = Math.min(vw - 1, x0 + 1);
      const wx = fx - x0;
      const v0 = probSmall[r0 + x0] * (1 - wx) + probSmall[r0 + x1] * wx;
      const v1 = probSmall[r1 + x0] * (1 - wx) + probSmall[r1 + x1] * wx;
      upProb[outRow + x] = v0 * (1 - wy) + v1 * wy;
    }
  }

  // Fast Guided Filter at full ROI resolution -> laser-sharp edges!
  const inv255 = 1 / 255;
  const guideI = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const k = i * 4;
    guideI[i] = (0.299 * data[k] + 0.587 * data[k + 1] + 0.114 * data[k + 2]) * inv255;
  }
  const rad = Math.max(4, Math.min(6, Math.round(1.15 * pxPerMm)));
  const refined = guidedFilterGray(guideI, upProb, W, H, rad, 0.0015);

  const samScoreMap = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    samScoreMap[i] = Math.round(refined[i] * 255);
  }

  return {
    samScoreMap,
    selectedMaskIdx,
    maskStats: maskStats.map(({ iou, areaPct }) => ({ iou, areaPct })),
    decodeMs: Math.round(performance.now() - t0),
  };
}
