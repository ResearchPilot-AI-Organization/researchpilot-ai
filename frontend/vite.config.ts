import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build goes into the Python package, so the app runs without Node.js.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { outDir: "../src/researchpilot/ui/static", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
