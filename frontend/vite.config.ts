import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// В режиме разработки запросы /api уходят на бэкенд (uvicorn на порту 8000).
// В собранном виде интерфейс раздаёт сам бэкенд, поэтому адреса везде относительные.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: process.env.TRILINGUA_API ?? "http://127.0.0.1:8000", changeOrigin: false },
    },
  },
  build: { outDir: "dist", sourcemap: false },
});
