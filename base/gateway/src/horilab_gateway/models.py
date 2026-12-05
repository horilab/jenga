"""화면과 백엔드가 주고받는 것 (jenga docs/decisions/0005-game-screen.md의 3, 4): 상태 밀기(WSS)의 메시지, 누름(REST)의
몸과 답, 누름 기록, 로봇 쪽 보기.

화면의 TypeScript 타입은 이 모델에서 뽑는다 (`schema/horilab-gateway.json` → `base/web/src/api.ts`).
"""

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from horilab_msgs import Message

ScreenKind = Literal["phone", "pc"]
"""누른 화면: phone 좁은 배치, pc 넓은 배치"""

SCREEN_NAMES: dict[ScreenKind, str] = {"phone": "폰", "pc": "PC"}
"""화면의 사람이 읽는 이름"""

RobotKind = Literal["demo", "fake", "robot"]
"""로봇 쪽: demo 백엔드 안의 흉내, fake 가짜 셋의 가짜 로봇(버스), robot horibot 로봇 모듈 (0005의 4)"""


class LockView(Message):
    """사람 확인 잠금 (horibot 0050의 7): 걸려 있을 때만 있다. 사람 쪽 신호로만 풀린다."""

    reason: str
    """건 까닭 (사람이 읽는 글: 사람 차례, 블록 채우기)"""
    by: str
    """건 쪽 (사람이 읽는 이름)"""
    since_ms: Annotated[int, Field(ge=0)]
    """건 때 [ms]: 버스 시각"""


class RobotView(Message):
    """화면이 보는 로봇 쪽 (0005의 2의 맨 위 띠). 컨트롤러 상태이지 게임의 생각이 아니다 (horibot 0046의 8)."""

    name: str
    """로봇 이름"""
    kind: RobotKind
    alive: bool
    """정지 길: 백엔드가 로봇 쪽과 이어져 있다. 거짓이면 화면의 정지가 로봇에 닿지 않는다"""
    connected: bool
    """로봇 쪽이 컨트롤러에 붙어 있다"""
    lock: LockView | None = None
    """사람 확인 잠금. 풀려 있으면 없다"""
    mode: str | None = None
    """컨트롤러 모드 (auto, manual …). 모르면 없다"""
    control: str | None = None
    """조종권을 쥔 쪽. 아무도 쥐지 않았으면 없다"""
    stopped: str | None = None
    """섰으면 그 까닭 (사람이 읽는 글). 서 있지 않으면 없다"""


class Full(Message):
    """붙자마자 보내는 지금 상태 전부."""

    kind: Literal["full"] = "full"
    parts: dict[str, JsonValue]
    """몫 이름 → 값 (`robot`은 `RobotView`). 응용이 제 몫을 더한다"""
    t: Annotated[int, Field(ge=0)]
    """버스 시각 [ms]"""


class Part(Message):
    """바뀐 몫 하나: 가장 새 값이다 (느린 화면은 사이 값을 건너뛴다)."""

    kind: Literal["part"] = "part"
    name: str
    value: JsonValue


class Tick(Message):
    """살아 있다는 표시: 보낼 몫이 없을 때 0.5초마다. 화면은 1초 넘게 아무것도 받지 못하면 흐리게 하고 단추를 막는다."""

    kind: Literal["tick"] = "tick"
    t: Annotated[int, Field(ge=0)]
    """버스 시각 [ms]"""


ServerMessage = Full | Part | Tick
"""백엔드가 화면에 보내는 것 (`kind`로 가른다)"""


class PressBody(Message):
    """누름 하나의 몸."""

    screen: ScreenKind


class LockRef(Message):
    """화면이 보고 누른 잠금: 같은 잠금인지는 까닭과 건 시각으로 가른다 (0005의 근거)."""

    reason: str
    since_ms: Annotated[int, Field(ge=0)]


class UnlockBody(PressBody):
    """잠금 풀기: 화면이 본 잠금을 싣는다. 백엔드는 지금 잠금과 같을 때만 사람 확인 키를 보낸다."""

    lock: LockRef


class PressReply(Message):
    """누름의 답."""

    forwarded: bool
    """로봇 쪽이나 게임에 넘겼다"""
    why: str = ""
    """넘기지 않은 까닭 (사람이 읽는 글)"""


class Press(Message):
    """누름 기록 (`<응용>/screen/press`): 백엔드가 받은 누름마다 버스에 내고, 기록기가 판 기록에 남긴다 (0005의 3).
    누른 때는 봉투의 버스 시각이다."""

    what: str
    """누른 것 (stop, unlock …)"""
    screen: ScreenKind
    forwarded: bool
    why: str = ""
    """넘기지 않은 까닭"""
