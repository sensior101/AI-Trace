import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// 개발 서버의 /api 요청을 FastAPI(8000)로 넘긴다.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true } },
  },
})
