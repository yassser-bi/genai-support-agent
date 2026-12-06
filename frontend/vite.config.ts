import { defineConfig } from "vite";

// En dev, /api est redirigé vers FastAPI (évite les soucis de CORS)
export default defineConfig({
  server: {
    proxy: {
      "/api": { target: "http://localhost:8000", rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
});
