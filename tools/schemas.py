"""정의 파일 뽑기 (docs/decisions/0003-run-side-structure.md의 1, 8): `schema/jenga-msgs.json`.

메시지 타입(`jenga_msgs`, 그 안의 `horilab_msgs` 타입)을 고치면 다시 뽑아 같이 커밋한다. 지금 타입과 같은지는
`tests/test_schemas.py`가 본다.

    uv run tools/schemas.py
"""

import json
from pathlib import Path

from jenga_msgs.schema import schema

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "schema" / "jenga-msgs.json"


def render() -> str:
    """정의 파일의 글 (줄바꿈은 LF, 끝에 줄바꿈 하나)."""
    return json.dumps(schema(), ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(OUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
