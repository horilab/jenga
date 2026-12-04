"""젠가가 쓰는 이름: 응용 자세(`jenga/…`, 0002의 1)와 장면의 묶음·물체 (0003의 3).

자세 표(`params/poses.json`)는 horibot 세션이 내고, 젠가는 판을 준비할 때 표의 자세를 이 이름으로 넣는다 (0003의 3).
"""

WAIT = "jenga/대기"
"""대기 자세 (0001의 사람 차례, 0002의 2)"""
PICK_VIEW = "jenga/보기/집는자리"
"""집는 자리를 보는 자세"""

TOWER = "jenga/탑"
"""장면의 탑 묶음: 보기가 끝나면 통째로 바꾼다"""
PICK_AREA = "jenga/집는자리"
"""장면의 집는 자리 묶음"""
DESK = "책상"
"""안전 평면 이름 (horibot의 data/installation.toml)"""

_INDEX = {-1: "-1", 0: "0", 1: "+1"}


def top_view(layer: int) -> str:
    """탑이 layer층일 때 맨 위를 보는 자세."""
    return f"jenga/보기/위/{layer:02d}"


def stack_start(layer: int, index: int) -> str:
    """처음 쌓기에서 자리 (layer, index)에 놓으러 가는 출발 자세 (다가가기 시작하는 곳)."""
    return f"jenga/쌓기/{layer:02d}/{_INDEX[index]}"


def slot_name(layer: int, index: int) -> str:
    """탑 묶음에서 자리의 블록."""
    return f"{TOWER}/{layer:02d}/{_INDEX[index]}"


def pick_name(i: int) -> str:
    """집는 자리 묶음에서 i번째로 본 블록."""
    return f"{PICK_AREA}/{i}"
