"""자세 표 파일 (0003의 3): horibot 세션이 설계 쪽 검토(horibot의 `studies/jenga.py`)로 내는 `params/poses.json`.

젠가는 판을 준비할 때 표의 자세를 응용 자세로 넣고(horibot 0050의 6), 이름에서 로봇이 할 수 있는 것을 읽는다: 밀 수
있는 자리와 쪽, 나온 끝을 무는 법, 탑 위에 놓을 수 있는 자리 (`jenga_skills.names`). 이름의 꼴은 `jenga_skills.names`에
있다. 끝점 자세는 본 블록 자세로 셈하고, 표의 자세는 그 동작을 시작하는 관절 각이다.

표는 한 번 셈한다 (2026-12-12 사용자: 판마다 몇 분씩 셈하지 않는다, 사람도 탑을 쌓는다). 판에서 로봇이 탑을 찾아
(`jenga_tower.locate`) 표의 탑 자리와 다르면 `PlaceTower`로 밀기·잡기·놓기의 출발 자세를 찾은 탑에서 셈한 끝점 자세로
다시 넣는다: 관절 각은 로봇 모듈의 IK가 표의 관절 각을 기준 자세로 풀어 팔 꼴을 지킨다 (UR의 qnear). 보는 자세는 화각이
넓어 그대로 둔다.
"""

from typing import Annotated

from pydantic import Field

from horilab_msgs import Ask, Message

Joints6 = Annotated[list[float], Field(min_length=6, max_length=6)]
"""관절 J1~J6의 값."""


class PoseTable(Message):
    """자세 표."""

    made: dict[str, str]
    """만든 것: horibot 커밋(`commit`)과 명령(`command`)"""
    poses_deg: dict[str, Joints6]
    """응용 자세 이름(`jenga/…`) → 관절 각 [°]"""


class PlaceTower(Ask):
    """탑을 찾은 자리로 응용 자세를 옮긴다 (2026-12-12). 답은 `TowerPlaced`다."""

    center_mm: Annotated[list[float], Field(min_length=2, max_length=2)]
    """찾은 탑 가운데 (셀 x, y) [mm]"""
    yaw_deg: float
    """홀수 층 블록의 길이 방향이 셀 x에서 z 둘레로 돈 각 [°]"""


class TowerPlaced(Message):
    """옮긴 응용 자세."""

    kept: list[str]
    """새 자리에서 다시 넣은 자세와 그대로 둔 자세의 이름 (로봇이 할 수 있는 것을 이것으로 다시 읽는다)"""
    dropped: list[str] = Field(default_factory=list)
    """새 자리에서 IK 해가 없어 뺀 이름"""
