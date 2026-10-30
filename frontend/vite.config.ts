import { defineConfig } from "vite";

/**
 * The API and the practice socket are proxied, so the page talks to its own
 * origin and CORS never enters the picture during development. In production
 * Nginx plays this role (CLAUDE.md 14).
 *
 * API_PORT moves the API off 8000 when another app holds it; pass the dev
 * server's own port with `--port`.
 */
const api = `127.0.0.1:${process.env.API_PORT ?? "8000"}`;

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      // Keys match by prefix, so each ends where its route does: a bare "/me"
      // also caught "/mediapipe/..." and sent the hand model to the API (404).
      // Keys starting with "^" are regular expressions.
      "/auth/": { target: `http://${api}`, changeOrigin: true },
      "/me/": { target: `http://${api}`, changeOrigin: true },
      "^/letters(/|$)": { target: `http://${api}`, changeOrigin: true },
      "^/health$": { target: `http://${api}`, changeOrigin: true },
      "/ws/": { target: `ws://${api}`, ws: true },
    },
  },
});
