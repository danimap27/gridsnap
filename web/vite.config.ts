import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  optimizeDeps: {
    exclude: ['manifold-3d', 'onnxruntime-web', 'onnxruntime-web/wasm'],
  },
  build: {
    target: 'esnext',
  },
});
