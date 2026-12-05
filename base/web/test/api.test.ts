// 뽑은 화면 타입(src/api.ts)이 정의 파일(schema/horilab-gateway.json)과 같은지. 다르면 `uv run tools/schemas.py`.

import { readFileSync } from "node:fs";
import { join } from "node:path";

import { expect, test } from "vitest";

import { apiTypes } from "../scripts/api-types.mjs";

const ROOT = join(import.meta.dirname, "..", "..", "..");

test("the screen types are generated from the current schema", async () => {
  const schema = readFileSync(join(ROOT, "schema", "horilab-gateway.json"), "utf8");
  const committed = readFileSync(join(ROOT, "base", "web", "src", "api.ts"), "utf8");
  expect(committed.replace(/\r\n/g, "\n")).toBe(await apiTypes(schema));
});
