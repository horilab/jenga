// 꾸러미마다의 vitest 설정을 한 번에 돌린다 (`corepack pnpm test`).
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    projects: ["base/web", "web"],
  },
});
