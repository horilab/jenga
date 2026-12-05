// 정의 파일(schema/horilab-gateway.json)에서 TypeScript 타입을 뽑는다 (jenga 0005의 4). 원본은 horilab_gateway의
// Pydantic 모델이고, 파일(src/api.ts)은 `uv run tools/schemas.py`가 이 스크립트를 불러 쓴다. 시험이 쓴 파일과 다시 뽑은
// 것이 같은지 본다. additionalProperties를 막아 칸 이름 오타가 타입 검사에 걸린다 (horibot 0046의 11 재기 5).
//
//     node scripts/api-types.mjs <정의 파일>     뽑은 타입을 표준 출력에 쓴다

import { readFileSync } from "node:fs";
import { argv, stdout } from "node:process";
import { pathToFileURL } from "node:url";

import { compile } from "json-schema-to-typescript";

const BANNER =
  "// 뽑은 파일이다. 고치지 않는다: 원본은 horilab_gateway의 모델이고, `uv run tools/schemas.py`로 다시 만든다.";

/** 제목을 모두 뗀다: Pydantic은 칸마다 제목을 달고, json-schema-to-typescript는 제목마다 타입 이름을 만든다.
 * 떼면 타입 이름은 정의의 이름(모델 이름)이 된다. */
function untitle(node) {
  if (Array.isArray(node)) {
    node.forEach(untitle);
  } else if (node !== null && typeof node === "object") {
    delete node.title;
    Object.values(node).forEach(untitle);
  }
  return node;
}

/** 정의 파일의 글에서 TypeScript 타입 파일의 글을 만든다. */
export async function apiTypes(schemaText) {
  const schema = untitle(JSON.parse(schemaText));
  schema.additionalProperties = false; // 뿌리는 정의를 모아 둔 것뿐이다
  return compile(schema, "HorilabScreen", {
    additionalProperties: false,
    bannerComment: BANNER,
    format: true,
    style: { printWidth: 100 },
    unreachableDefinitions: true,
  });
}

if (import.meta.url === pathToFileURL(argv[1]).href) {
  stdout.write(await apiTypes(readFileSync(argv[2], "utf8")));
}
