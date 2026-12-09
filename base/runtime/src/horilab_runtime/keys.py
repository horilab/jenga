"""버스 키 (jenga 0003의 7). 응용 모듈의 키는 응용 이름 아래에 둔다: `<응용>/<무엇>/<모듈>`.

horibot의 키(`robot/<로봇>/…`, `cell/…`)는 horibot 0050의 2다.
"""

import re

CELL_CLOCK = "cell/clock"
"""버스 시각: 로봇 모듈이 10 ms마다 낸다 (horibot 0050의 11)"""

_NAME = re.compile(r"[a-z][a-z0-9-]*")


def check_name(name: str) -> str:
    """응용과 모듈 이름: 소문자로 시작하고 소문자, 숫자, `-`만 쓴다 (키의 한 마디가 된다)."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"이름은 소문자로 시작하고 소문자, 숫자, -만 쓴다: {name!r}")
    return name


def alive(app: str, module: str = "*") -> str:
    """살아 있음 토큰: 모듈이 준비를 마치면 내고, 끝나거나 죽으면 사라진다."""
    return f"{app}/alive/{module}"


def health(app: str, module: str = "*") -> str:
    """건강 (`Health`)."""
    return f"{app}/health/{module}"


def shutdown(app: str, module: str) -> str:
    """끄기 신호 (`Shutdown`): 띄우개가 보낸다."""
    return f"{app}/shutdown/{module}"


def steps(app: str, module: str) -> str:
    """실행기의 물음 기록 (`StepRecord`)."""
    return f"{app}/steps/{module}"


def run(app: str) -> str:
    """판 정보 (`RunInfo`): 판을 연 모듈이 낸다."""
    return f"{app}/run"


def policy(app: str, name: str) -> str:
    """정책에 묻기 (묻고 답): 정책 실행기가 받는다."""
    return f"{app}/policy/{name}"


def policies(app: str) -> str:
    """정책 실행기가 내는 정책의 명세 (묻고 답): 판 정보에 정책 판을 남길 때 묻는다."""
    return f"{app}/policies"


def decisions(app: str, name: str) -> str:
    """정책 결정의 기록 (`Decision`): 묻고 답은 기록기에 가지 않아 실행기가 다시 낸다."""
    return f"{app}/decisions/{name}"


def perception(app: str) -> str:
    """인식에 묻기 (묻고 답): 인식 모듈이 받는다. 물음과 답은 묻는 쪽의 실행기가 수 기록에 남긴다."""
    return f"{app}/perception/look"


def press(app: str) -> str:
    """화면의 누름 기록 (`horilab_gateway.Press`): 백엔드가 받은 누름마다 낸다 (jenga 0005의 3)."""
    return f"{app}/screen/press"
