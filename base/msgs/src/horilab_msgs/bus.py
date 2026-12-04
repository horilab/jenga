"""버스의 바탕 메시지 (jenga 0003의 1, 6, 7): 봉투, 건강, 끄기 신호, 판 정보, 실행기의 물음 기록.

봉투는 horibot 버스(horibot 0050의 3)와 같은 꼴이다: 기록, 빠진 메시지 세기, 읽는 도구가 하나로 된다.
"""

import re
from typing import Annotated, Literal

from pydantic import Field, JsonValue

from horilab_msgs.base import Message


class Envelope(Message):
    """버스로 오가는 메시지 하나."""

    sender: str
    """보낸 모듈 이름"""
    type: str
    """`body`의 종류 이름 (`type_name`)"""
    id: int | None = None
    """명령 번호: 묻고 답의 짝. 보내는 모듈이 매긴다"""
    seq: Annotated[int, Field(ge=0)]
    """보낸 모듈의 메시지 차례: 빠진 메시지를 센다"""
    t: Annotated[int, Field(ge=0)]
    """버스 시각 [ms]"""
    body: JsonValue = None


def type_name(kind: type[Message]) -> str:
    """메시지 종류 이름: 클래스 이름의 snake_case (`RunInfo` → `run_info`)."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", kind.__name__).lower()


def wrap(msg: Message, *, sender: str, seq: int, t: int, id: int | None = None) -> Envelope:
    """메시지를 봉투에 넣는다."""
    return Envelope(
        sender=sender,
        type=type_name(type(msg)),
        id=id,
        seq=seq,
        t=t,
        body=msg.model_dump(mode="json"),
    )


def unwrap[M: Message](envelope: Envelope, kind: type[M]) -> M:
    """봉투에서 kind 메시지를 꺼낸다. 종류가 다르면 ValueError다."""
    if envelope.type != type_name(kind):
        raise ValueError(f"{type_name(kind)}을 바랐는데 {envelope.type}이 왔다")
    return kind.model_validate(envelope.body)


HealthState = Literal["starting", "ok", "warning", "error", "stopping"]


class Health(Message):
    """모듈의 건강: 띄우개가 모으고 화면에 보인다 (horibot 0046의 9)."""

    state: HealthState
    detail: str = ""
    """사람이 읽는 글: 무엇을 하는지, 무엇을 기다리는지, 무엇이 틀렸는지"""


class Shutdown(Message):
    """끄기 신호: 띄우개가 모듈 하나에 보낸다 (0003의 7). 모듈은 다음 물음 앞에서 흐름을 멈추고 정리한 뒤 끝난다."""

    reason: str = ""


RunKind = Literal["real", "sim", "fake"]
"""real: 실물, sim: 시뮬레이션, fake: 가짜 셋 (로봇과 세상을 프로세스 안에서 흉내 낸다)"""


class RunInfo(Message):
    """판 정보의 바탕 몫 (0003의 6의 game.json). 응용이 제 몫을 더한다."""

    app: str
    name: str
    """판 폴더 이름"""
    kind: RunKind
    started: str
    """시작한 벽시계 시각 (ISO 8601)"""
    commits: dict[str, str] = Field(default_factory=dict)
    """레포 → 커밋. 커밋하지 않은 고침이 있으면 끝에 `+`"""
    ended: str | None = None
    """끝난 방식. 도는 중이면 없다"""


StepPhase = Literal["ask", "reply", "error"]


class StepRecord(Message):
    """실행기가 물음마다 앞뒤로 남기는 기록 (0003의 3, 6의 수 기록). 나가는 직선은 물음에 실려 있다."""

    n: Annotated[int, Field(ge=1)]
    """물음 차례"""
    phase: StepPhase
    """ask: 보내기 전, reply: 답을 받은 뒤, error: 답 대신 예외(멈춤, 끄기)가 왔을 때"""
    type: str
    """물음이나 답의 클래스 이름, 또는 예외 이름"""
    body: JsonValue = None
    t: Annotated[int, Field(ge=0)]
    """버스 시각 [ms]"""
