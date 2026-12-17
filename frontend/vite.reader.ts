import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { copyFileSync, cpSync, mkdirSync } from 'node:fs'

// Classic scripts avoid file:// module restrictions in WKWebView. No CDN or localhost server.
export default defineConfig({
  base: './',
  publicDir: false,
  plugins: [
    react(),
    {
      name: 'reader-resources',
      writeBundle() {
        const out = '../macos/dist/Resources'
        cpSync('node_modules/@coderline/alphatab/dist/font', `${out}/Web/font`, { recursive: true })
        cpSync('../macos/examples', `${out}/Examples`, { recursive: true })
        copyFileSync('src/reader/index.html', `${out}/Web/index.html`)
        copyFileSync(
          'node_modules/@coderline/alphatab/dist/soundfont/sonivox.sf2',
          `${out}/sonivox.sf2`,
        )
        mkdirSync(`${out}/Licenses`, { recursive: true })
        copyFileSync('../macos/Apache-2.0.txt', `${out}/Licenses/Apache-2.0.txt`)
        for (const name of [
          'react',
          'react-dom',
          'scheduler',
          '@coderline/alphatab',
          'lucide-react',
          'midi-file',
          '@coderline/alphatab/dist/soundfont',
        ]) {
          copyFileSync(
            `node_modules/${name}/LICENSE${name === 'midi-file' ? '.md' : ''}`,
            `${out}/Licenses/${name.split('/').at(-1)}.txt`,
          )
        }
      },
    },
  ],
  build: {
    outDir: '../macos/dist/Resources',
    emptyOutDir: true,
    target: 'safari16',
    chunkSizeWarningLimit: 1800,
    cssCodeSplit: false,
    rollupOptions: {
      input: 'src/reader/main.tsx',
      output: {
        format: 'iife',
        inlineDynamicImports: true,
        entryFileNames: 'Web/reader.js',
        assetFileNames: 'Web/[name][extname]',
      },
    },
  },
})
