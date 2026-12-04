"""정의 파일이 지금 메시지 타입과 같은지 (0003의 8). 다르면 `uv run tools/schemas.py`로 다시 뽑아 같이 커밋한다."""

import json
from pathlib import Path

from jenga_msgs.schema import schema

ROOT = Path(__file__).resolve().parents[1]


def test_jenga_msgs_schema_is_current() -> None:
    path = ROOT / "schema" / "jenga-msgs.json"
    assert path.exists(), "정의 파일이 없다: uv run tools/schemas.py"
    committed = json.loads(path.read_text(encoding="utf-8"))
    assert committed == schema(), "정의 파일이 메시지 타입과 다르다: uv run tools/schemas.py"
