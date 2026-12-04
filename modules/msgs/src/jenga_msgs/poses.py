"""자세 표 파일 (0003의 3): horibot 세션이 설계 쪽 검토(horibot의 `studies/jenga.py`)로 내는 `params/poses.json`.

젠가는 판을 준비할 때 표의 자세를 응용 자세로 넣고(horibot 0050의 6), 이름에서 로봇이 할 수 있는 것을 읽는다: 밀 수
있는 자리와 쪽, 나온 끝을 무는 법, 탑 위에 놓을 수 있는 자리 (`jenga_skills.names`). 이름의 꼴은 `jenga_skills.names`에
있다. 끝점 자세는 본 블록 자세로 셈하고, 표의 자세는 그 동작을 시작하는 관절 각이다.
"""

from typing import Annotated

from pydantic import Field

from horilab_msgs import Message

Joints6 = Annotated[list[float], Field(min_length=6, max_length=6)]
"""관절 J1~J6의 값."""


class PoseTable(Message):
    """자세 표."""

    made: dict[str, str]
    """만든 것: horibot 커밋(`commit`)과 명령(`command`)"""
    poses_deg: dict[str, Joints6]
    """응용 자세 이름(`jenga/…`) → 관절 각 [°]"""
