"""정의 파일 뽑기 (docs/decisions/0003-run-side-structure.md의 1, 8, 0005의 4).

- `schema/jenga-msgs.json`: 메시지 타입(`jenga_msgs`, 그 안의 `horilab_msgs` 타입)
- `schema/horilab-gateway.json`: 화면과 백엔드가 주고받는 바탕 타입(`horilab_gateway`)과, 거기서 뽑은 화면 타입
  `base/web/src/api.ts` (json-schema-to-typescript. 화면 꾸러미가 있어야 한다: `corepack pnpm install`)

타입을 고치면 다시 뽑아 같이 커밋한다. 지금 타입과 같은지는 `tests/test_schemas.py`와 화면 시험이 본다.

    uv run tools/schemas.py
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from horilab_gateway.schema import schema as gateway_schema
from jenga_msgs.schema import schema as jenga_schema

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    ROOT / "schema" / "jenga-msgs.json": jenga_schema,
    ROOT / "schema" / "horilab-gateway.json": gateway_schema,
}
WEB_API = ROOT / "base" / "web" / "src" / "api.ts"
API_TYPES = ROOT / "base" / "web" / "scripts" / "api-types.mjs"


def render(content: dict[str, Any]) -> str:
    """정의 파일의 글 (줄바꿈은 LF, 끝에 줄바꿈 하나)."""
    return json.dumps(content, ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    for path, make in SCHEMAS.items():
        path.parent.mkdir(exist_ok=True)
        path.write_text(render(make()), encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT).as_posix())
    if not (ROOT / "node_modules").is_dir():
        sys.exit("화면 꾸러미가 없다: `corepack pnpm install`을 먼저 돌린다")
    result = subprocess.run(
        ["node", str(API_TYPES), str(ROOT / "schema" / "horilab-gateway.json")],
        cwd=API_TYPES.parent.parent,
        capture_output=True,
        check=True,
    )
    WEB_API.write_bytes(result.stdout.replace(b"\r\n", b"\n"))
    print(WEB_API.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
