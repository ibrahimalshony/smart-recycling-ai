import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  // GitHub Actions supplies /smart-recycling-ai/
  // Local development and preview default to /
  base: process.env.VITE_BASE_PATH || '/',

  plugins: [react()],

  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: true,

    allowedHosts: [
      '.prod.r.colab.dev',
      '.codatalab-user-runtimes.internal'
    ],

    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true
      }
    }
  }
})
