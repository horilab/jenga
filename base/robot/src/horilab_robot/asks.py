"""로봇 포트 (jenga 0003의 1, 3): 솜씨와 흐름이 로봇에 보내는 물음과 그 답. horibot 버스(horibot 0050)의 묶음 가운데
쓰는 것만 적는다.

- 물음은 단계 생성기가 낸다 (`horilab_msgs.steps`). 버스 어댑터(0003의 9의 단계 5)가 horibot 로봇 모듈의 메시지로
  바꾸고, 시험은 가짜 로봇(`horilab_robot.fake`)이 답한다. 버스가 바뀌면 어댑터만 고치고, 포트는 버스가 포트에 없는
  값을 바랄 때만 고친다 (붙일 때의 무게).
- 버스가 받지 않을 물음은 포트에서 막는다: 손가락과 책상의 짝(`Contact`), 쥔 것 없이 풀기(가짜 로봇).
- 자세는 셀 좌표계에서 본 도구 끝점(TCP)이고 길이는 mm다. 도구 좌표계는 컨트롤러와 같다: z가 도구 축(플랜지 밖으로),
  x가 손가락이 벌어지는 쪽이다 (horibot의 data/installation.toml의 [tool]).
- 로봇이 서서 물음이 끝나지 못하면 실행기가 `Stopped`를 그 물음 자리에서 던진다.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from horilab_msgs import Ask, Message, Pose, Vec3

Joint6 = Annotated[list[float], Field(min_length=6, max_length=6)]
"""관절 J1~J6의 값."""

DESK = "책상"
"""책상: 닿아도 되는 짝에서 로봇 설정의 책상 면을 가리키는 이름 (horibot 0050의 5)."""


class Named(Message):
    """이름 붙은 자세: 공통 자세(`rest`, `rest_above`, `home`, 설치 설정에 있으면 `ready`)나 응용 자세
    (`<응용>/<자세>`, horibot 0050의 4, 6)."""

    kind: Literal["named"] = "named"
    name: str


class Joints(Message):
    """관절 각."""

    kind: Literal["joints"] = "joints"
    q_deg: Joint6
    """관절 각 [°]"""


class ToPose(Message):
    """끝점 자세: 앞 자세에 가장 가까운 IK 해로 간다."""

    kind: Literal["pose"] = "pose"
    pose: Pose


Goal = Annotated[Named | Joints | ToPose, Field(discriminator="kind")]
"""길 찾아 갈 곳."""


class Contact(Message):
    """이 이동에서 닿아도 되는 짝 (horibot 0050의 5). 손가락과 책상은 짝이 되지 않는다: 컨트롤러가 늘 제 여유로 막는
    마지막 안전이다."""

    part: Literal["fingers", "held"]
    """fingers: 그리퍼의 두 손가락. held: 쥔 물체 (`Attach`로 붙인 것)"""
    other: str
    """장면의 물체 이름이나 묶음 이름, 또는 책상(`DESK`)"""

    @model_validator(mode="after")
    def _fingers_never_touch_the_desk(self) -> Self:
        if self.part == "fingers" and self.other == DESK:
            raise ValueError(
                "손가락과 책상은 짝이 되지 않는다: 컨트롤러가 늘 막는다 (horibot 0050의 5)"
            )
        return self


class PathTo(Ask):
    """길 찾아 가기: 로봇 모듈이 장면을 피하는 길을 찾아 관절 이동으로 간다. 답은 `Moved`다."""

    to: Goal
    precise: bool = False
    """정밀하게 서기: 늘 같은 마지막 움직임으로 다가간다 (보는 자세, 미는 자세)"""
    allowed: list[Contact] = Field(default_factory=list)


class Line(Ask):
    """직선 이동: 끝점이 곧게 간다. 답은 `Moved`다."""

    to: Pose
    speed_mm_s: float | None = None
    """끝점의 빠르기 [mm/s]. 없으면 로봇 설정의 값"""
    allowed: list[Contact] = Field(default_factory=list)
    exit_to: Pose | None = None
    """나가는 직선: 이 물음 도중에 서면, 이어 갈 때 이 자세로 곧게 나온다. 없으면 나가는 직선이 없다"""


class GuardedLine(Ask):
    """지킴이 있는 직선: 서보 부하가 기준 넘게 바뀌면 서서 버틴다 (놓을 때 닿을 때까지 내려가기, 밀기). 답은
    `Guarded`다."""

    to: Pose
    speed_mm_s: float
    """끝점의 빠르기 [mm/s]"""
    load_change_percent: float
    """서는 기준: 팔 관절 하나라도 서보 부하가 출발 때보다 이만큼 넘게 바뀌면(어느 쪽이든) 선다 [%] (horibot 0050의 9)"""
    allowed: list[Contact] = Field(default_factory=list)
    exit_to: Pose | None = None
    """나가는 직선 (`Line`과 같다)"""


GripAction = Literal["move", "expand", "close", "release"]
"""move: 그 폭으로 간다. expand: 홈에 넣은 손가락을 벌려 잡는다. close: 닫아 잡는다. release: 쥔 것을 푼다(잡은 쪽의
반대로 그 폭까지 간다). release는 쥔 것이 있을 때만 쓴다: 잡은 쪽이 있어야 갈 쪽이 정해진다 (horibot 0050의 8)."""


class Grip(Ask):
    """그리퍼 (horibot 0050의 8). expand와 close는 그 폭 전에 막혀 서면 잡은 것이다. 답은 `Gripped`다."""

    action: GripAction
    width_mm: float
    """가려는 열림 폭 [mm]"""


class Box(Message):
    """장면의 상자."""

    pose: Pose
    """가운데의 자세"""
    size_mm: Vec3
    """크기 [mm]: 상자 좌표계의 x, y, z 쪽"""


class SceneSet(Ask):
    """장면의 묶음을 통째로 바꾼다. 빈 묶음이면 비운다. 답은 `Done`이다."""

    group: str
    boxes: dict[str, Box] = Field(default_factory=dict)
    """물체 이름 → 상자"""


class Attach(Ask):
    """쥔 물체를 도구에 붙인다: 지금 자리의 상자와 무게를 준다. 같은 이름이 장면의 묶음에 있으면 거기서 뺀다 (버스에서는
    붙인 물체가 제 묶음에 남아 묶음을 바꾸면 같이 빠지므로, 어댑터가 묶음 없이 다시 넣고 붙인다). 답은 `Done`이다."""

    name: str
    box: Box
    mass_g: Annotated[float, Field(gt=0)]
    """무게 [g]: 컨트롤러의 관절 각 보정에 든 짐으로 들어간다. 블록 하나에도 J5가 물러서 손끝이 밀린다 (horibot 0050의
    8). 무게 중심은 상자 가운데로 본다"""


class Detach(Ask):
    """붙인 물체를 지금 자리에 두고 묶음에 넣는다 (버스의 떼기는 묶음을 받지 않아, 어댑터가 뗀 자리에 같은 이름으로 그
    묶음에 다시 넣는다). 답은 `Done`이다."""

    name: str
    group: str


class Lock(Ask):
    """사람 확인 잠금을 건다 (jenga 0002의 1). 걸고 바로 답한다. 화면에 까닭을 보인다. 답은 `Locked`다."""

    reason: str


class WaitUnlock(Ask):
    """잠금이 풀릴 때까지 기다린다. 푸는 것은 사람 쪽 신호뿐이다. 이미 풀렸으면 바로 답한다. 답은 `Unlocked`다."""


StopCause = Literal["stop", "protective", "heat", "takeover"]
"""멈춤 (jenga 0003의 2의 표). stop: 정지(조종권이 풀린다). protective: 보호 정지나 고장. heat: 과열 보호 정지.
takeover: 사람 끼어들기(잠금이 걸린다). 게임이 죽는 것은 실행기 밖의 일이다."""


class Resume(Ask):
    """멈춤 뒤 사람이 할 일을 마치고 이어 가라고 할 때까지 기다린다: 정지와 보호 정지는 화면의 "이어서", 끼어들기는
    잠금 풀기다. 답은 `Done`이다."""

    cause: StopCause


class TakeControl(Ask):
    """조종권을 받는다 (멈춤 뒤 다시). 답은 `Done`이다."""


class ReadState(Ask):
    """지금 상태. 답은 `RobotState`다."""


class Rest(Ask):
    """쉬러 보낸다 (horibot 0050의 10): 로봇 모듈이 장면을 피해 쉬는 자세 위로 간 뒤 쉬는 자세에서 토크를 끈다. 쥔
    것이 있으면 받지 않는다. 답은 `Done`이다."""


class Wake(Ask):
    """일어난다 (horibot 0050의 10): 쉬는 자세 위에서 선 뒤, 로봇 모듈이 장면을 피해 갈 곳에 간다. 답은 `Done`이다."""

    to: Goal | None = None
    """갈 곳. 없으면 설치 설정의 준비 자세, 그것도 없으면 홈 자세다"""


class Moved(Message):
    """이동이 끝났다."""

    tcp: Pose | None = None
    """선 자세 (끝점). 모르면 없다"""


class Guarded(Message):
    """지킴이 있는 직선이 끝났다."""

    tcp: Pose
    """선 자세 (끝점)"""
    tripped: bool
    """지킴이에 서면 참, 끝까지 가면 거짓"""
    load_change_percent: float | None = None
    """가는 동안 팔 관절의 서보 부하가 출발 때보다 가장 크게 바뀐 양 [%]. 모르면 없다"""


class Gripped(Message):
    """그리퍼가 섰다."""

    holding: bool
    """쥔 것이 있다"""
    width_mm: float
    """열림 폭 [mm]"""


class Locked(Message):
    """잠금이 걸렸다."""

    t_ms: Annotated[int, Field(ge=0)]
    """건 버스 시각 [ms]: 응용은 이 때를 차례의 경계로 쓸 수 있다 (jenga 0004의 1)"""


class Unlocked(Message):
    """잠금이 풀렸다."""

    t_ms: Annotated[int, Field(ge=0)]
    """푼 버스 시각 [ms]"""


class Done(Message):
    """물음이 끝났다."""


class RobotState(Message):
    """지금 상태 (jenga 0002의 1의 상태 가운데 솜씨와 흐름이 쓰는 것)."""

    tcp: Pose | None
    """끝점. 모르면 없다"""
    holding: bool
    """그리퍼가 쥔 것이 있다"""
    temp_c: list[float | None]
    """서보 온도 [°C]: 관절 J1~J6과 그리퍼. 읽지 못한 서보는 없다"""
    temp_warn_c: float
    """알림 기준 [°C] (로봇 정보의 한계)"""
    temp_rest_c: float
    """쉬는 기준 [°C]: 넘으면 과열 보호 정지다"""


class Stopped(Exception):
    """멈춤: 로봇이 서서 물음이 끝나지 못했다. 실행기가 그 물음 자리에서 단계 생성기 안으로 던진다."""

    def __init__(self, cause: StopCause, during: Ask) -> None:
        super().__init__(f"{cause}: {type(during).__name__}")
        self.cause: StopCause = cause
        self.during = during
        """끝나지 못한 물음"""
