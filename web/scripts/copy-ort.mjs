import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const srcDir = path.join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = path.join(root, 'public', 'ort');

fs.mkdirSync(dstDir, { recursive: true });

for (const name of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  const src = path.join(srcDir, name);
  const dst = path.join(dstDir, name);
  if (!fs.existsSync(src)) {
    throw new Error(`Missing ONNX Runtime Web asset: ${src}`);
  }
  fs.copyFileSync(src, dst);
}

console.log('[copy-ort] Copied onnxruntime-web SIMD WASM runtime to public/ort/');
