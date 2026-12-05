import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  test: {
    name: "jenga-web",
    environment: "happy-dom",
    include: ["test/**/*.test.{ts,tsx}"],
  },
});
