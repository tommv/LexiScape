import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Relative base (`./`) ensures the built `dist/` works on GitHub Pages subpaths,
// static hosts, or local previews without path rewrites.
export default defineConfig({
  base: "./",
  plugins: [react()],
  worker: {
    format: "es",
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          xlsx: ["xlsx"],
          vendor: ["react", "react-dom", "papaparse", "lucide-react"],
        },
      },
    },
  },
});
