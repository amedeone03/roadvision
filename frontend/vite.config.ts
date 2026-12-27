import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// `--mode demo` builds the public demo: the results page with saved files, no API.
export default defineConfig(({ mode }) => ({
  plugins: [react()],
  ...(mode === 'demo'
    ? {
        base: './',
        publicDir: '../demo/results',
        build: { outDir: 'dist-demo' },
      }
    : {}),
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/health': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: './src/test/setup.ts',
    css: true,
  },
}))
