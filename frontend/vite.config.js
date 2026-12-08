import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The /api proxy keeps the phone talking to one origin, so no CORS setup is
// needed when the teacher opens the UI at http://<laptop-ip>:5173.
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
    },
  },
})
