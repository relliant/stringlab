import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { cpSync } from 'node:fs'

// Ship the engraving font locally, including its OFL license.
cpSync('node_modules/@coderline/alphatab/dist/font', 'public/font', { recursive: true })
export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    proxy: {
      '/api': { target: process.env.STRINGLAB_API || 'http://127.0.0.1:8787', changeOrigin: false },
    },
  },
  build: { chunkSizeWarningLimit: 1500 },
  test: { include: ['src/**/*.test.ts'] },
})
