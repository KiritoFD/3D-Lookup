import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

/**
 * Portable single-file HTML build configuration (`npm run build:standalone`).
 * Bundles React, Three.js, Tailwind CSS, all 36 calibrated historical stele datasets,
 * Loop v4 verifier, and offline 36-stele corpus into a single self-contained HTML file
 * (`demo/index.html`) that opens directly via file:// or any static host (GitHub Pages, S3, Nginx).
 */
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss(), viteSingleFile()],
  build: {
    outDir: 'demo',
    emptyOutDir: false,
    assetsInlineLimit: 100_000_000,
    cssCodeSplit: false,
    rollupOptions: {
      output: {
        inlineDynamicImports: true,
      },
    },
  },
});
