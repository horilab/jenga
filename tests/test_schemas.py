"""정의 파일이 지금 타입과 같은지 (0003의 8, 0005의 4). 다르면 `uv run tools/schemas.py`로 다시 뽑아 같이 커밋한다.
화면 타입(base/web/src/api.ts)이 정의 파일과 같은지는 화면 시험이 본다."""

import json
from pathlib import Path

from horilab_gateway.schema import schema as gateway_schema
from jenga_msgs.schema import schema as jenga_schema

ROOT = Path(__file__).resolve().parents[1]


def test_jenga_msgs_schema_is_current() -> None:
    path = ROOT / "schema" / "jenga-msgs.json"
    assert path.exists(), "정의 파일이 없다: uv run tools/schemas.py"
    committed = json.loads(path.read_text(encoding="utf-8"))
    assert committed == jenga_schema(), "정의 파일이 메시지 타입과 다르다: uv run tools/schemas.py"


def test_gateway_schema_is_current() -> None:
    path = ROOT / "schema" / "horilab-gateway.json"
    assert path.exists(), "정의 파일이 없다: uv run tools/schemas.py"
    committed = json.loads(path.read_text(encoding="utf-8"))
    assert committed == gateway_schema(), "정의 파일이 화면 타입과 다르다: uv run tools/schemas.py"
