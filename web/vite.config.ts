// 젠가 화면의 Vite 설정 (docs/decisions/0005-game-screen.md의 4).
// - 개발: `corepack pnpm dev`가 화면을 띄우고 `/api`(REST와 웹소켓)를 PC에서 띄운 백엔드로 넘긴다
//   (`uv run horilab-launch stacks/fake-screen.toml`). 넘길 때 출처가 그대로라 백엔드의 출처 검사를 지난다.
// - 만들기: dist/에 쓰고, 백엔드가 이 폴더를 낸다 (`python -m jenga_backend --web web/dist`).

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

/** 백엔드의 주소 (jenga_backend의 기본 포트) */
const BACKEND = process.env.JENGA_BACKEND ?? "http://127.0.0.1:8700";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/api": { target: BACKEND, ws: true },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
