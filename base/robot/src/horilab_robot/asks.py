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
    """끝점 자세: 기준 자세(`near_deg`, 없으면 앞 자세)에 가장 가까운 IK 해로 간다 (horibot 0055의 1, UR의 qnear).
    로봇 모듈은 팔 꼴을 스스로 바꾸지 않는다: 그 해의 길이 막히면 `Blocked`이고, 다른 꼴은 흐름이 `Ik`로 해를 물어
    기준으로 준다."""

    kind: Literal["pose"] = "pose"
    pose: Pose
    near_deg: Joint6 | None = None
    """기준 자세 [°]: 이 관절 각에 가장 가까운 해. 없으면 앞 자세(줄의 앞 이동이 끝나는 자세, 줄이 비면 지금 자세)"""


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


class Margin(Message):
    """이 이동에서만 바꾸는 물체의 여유 (horibot 0050의 5): 장면의 물체나 묶음 하나. 장면에 넣을 때의 여유(어댑터의
    값)로는 막히는데 닿으면 지킴이가 세우는 이동에 쓴다. 겹침은 여유와 상관없이 늘 막힌다."""

    other: str
    """장면의 물체 이름이나 묶음 이름"""
    mm: Annotated[float, Field(ge=0.0, le=200.0)]
    """여유 [mm]"""


class Keep(Message):
    """든 물체의 방향 조건 (horibot 0055의 2): 가는 내내 쥔 물체(없으면 도구)의 축 `axis`와 셀 좌표계의 방향 `toward`
    사이의 각이 `max_deg`를 넘지 않는다. `toward` 둘레로 도는 것은 자유다. 로봇 모듈이 길을 따라 보정 기구학으로 재고,
    넘는 이동은 `Blocked`다. 길 찾기는 조건을 지키는 손목 꼴 안에서 찾는다. 정밀하게 서기와는 같이 쓰지 않는다: 마지막
    다가감이 J2+J3+J4를 12° 바꿔 든 물체가 그만큼 기운다."""

    held: bool = True
    """참이면 붙인 물체(`Attach`)의 좌표계, 거짓이면 도구 좌표계 (끝점)"""
    axis: Vec3
    """그 좌표계의 축 (0이 아닌 벡터, 길이는 상관없다): 블록이면 윗면 법선"""
    toward: Vec3 | None = None
    """셀 좌표계의 방향 (0이 아닌 벡터). 없으면 위 (+z)"""
    max_deg: Annotated[float, Field(gt=0.0, le=180.0)]
    """넘지 않을 각 [°]"""

    @model_validator(mode="after")
    def _nonzero(self) -> Self:
        for name, v in (("axis", self.axis), ("toward", self.toward)):
            if v is not None and not any(v):
                raise ValueError(f"방향 조건의 {name}이 0 벡터다")
        return self


def _not_precise_with_keep(precise: bool, keep: Keep | None) -> None:
    if precise and keep is not None:
        raise ValueError(
            "정밀하게 서기와 방향 조건은 같이 쓰지 않는다 (horibot 0055의 2): 든 물체는 바로 위의 다가가는 점까지 간 뒤"
            " 직선으로 내려간다"
        )


class PathTo(Ask):
    """길 찾아 가기: 로봇 모듈이 장면을 피하는 길을 찾아 관절 이동으로 간다. 답은 `Moved`다."""

    to: Goal
    precise: bool = False
    """정밀하게 서기: 늘 같은 마지막 움직임으로 다가간다 (보는 자세, 미는 자세)"""
    allowed: list[Contact] = Field(default_factory=list)
    margins: list[Margin] = Field(default_factory=list)
    keep: Keep | None = None
    """든 물체의 방향 조건. 없으면 보지 않는다"""
    blend_mm: Annotated[float, Field(ge=0.0, le=100.0)] | None = None
    """찾은 경유 자세 사이를 서지 않고 잇는 겹침의 상한 [mm] (horibot 0033의 블렌드): 로봇 모듈이 이 값, 5, 0의 차례로
    계획해 장면과 견주고 처음 지나는 값으로 가서, 꺾인 길에서 팔이 벗어나는 양은 쓴 값 안이다. 없으면 경유 자세마다
    선다. 따로 보낸 두 물음 사이는 잇지 않는다"""

    @model_validator(mode="after")
    def _keep_is_not_precise(self) -> Self:
        _not_precise_with_keep(self.precise, self.keep)
        return self


class Go(Ask):
    """곧은 관절 이동: 길을 찾지 않고 관절마다 곧게 간다 (사슬로 미리 본 풀이를 그대로 갈 때). 답은 `Moved`다."""

    to: Goal
    precise: bool = False
    """정밀하게 서기 (`PathTo`와 같다)"""
    allowed: list[Contact] = Field(default_factory=list)
    margins: list[Margin] = Field(default_factory=list)
    keep: Keep | None = None
    """든 물체의 방향 조건 (`PathTo`와 같다)"""
    speed_percent: float | None = None
    """빠르기 [%] (1 ~ 100). 없으면 100"""

    @model_validator(mode="after")
    def _keep_is_not_precise(self) -> Self:
        _not_precise_with_keep(self.precise, self.keep)
        return self


class Line(Ask):
    """직선 이동: 끝점이 곧게 간다. 답은 `Moved`다."""

    to: Pose
    speed_mm_s: float | None = None
    """끝점의 빠르기 [mm/s]. 없으면 로봇 설정의 값"""
    allowed: list[Contact] = Field(default_factory=list)
    margins: list[Margin] = Field(default_factory=list)
    keep: Keep | None = None
    """든 물체의 방향 조건 (`PathTo`와 같다)"""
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
    margins: list[Margin] = Field(default_factory=list)
    keep: Keep | None = None
    """든 물체의 방향 조건 (`PathTo`와 같다)"""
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


ChainStep = Go | Line | GuardedLine | Grip | Attach | Detach
"""사슬의 걸음: 움직이는 물음과 같은 꼴이다. 그리퍼는 그 폭의 손가락으로 그 뒤 이동을 보고, 붙이기·떼기는 그 사슬
안에서만 한다 (장면을 바꾸지 않는다)."""


class Chain(Ask):
    """사슬 물음 (horibot 0050의 4): 걸음을 차례로, 움직이지 않고 본다. 이동마다 앞 걸음의 끝 자세에서 컨트롤러에 계획만
    받고(로봇 자신·책상·벽, 관절 한계) 실행과 같은 장면 검사로 견준다. 조종권 없이 묻고, 첫 막힘에서 멈춘다. 답은
    `Checked`다."""

    steps: list[ChainStep]
    start: Joints | Named | None = None
    """시작 자세. 없으면 지금 자세 (줄에 선 이동이 있으면 그 끝)"""
    fingers_mm: float | None = None
    """시작 손가락 폭 [mm]. 없으면 지금 폭"""


class StepChecked(Message):
    """사슬 걸음 하나의 답."""

    ok: bool
    """지난다 (이동이 아닌 걸음은 받으면 참)"""
    end_deg: Joint6 | None = None
    """이동의 끝 관절 각 [°]"""
    duration_s: float | None = None
    """이동의 시간 [s] (속도 비율 100 %에서)"""
    nearest: str | None = None
    """이동에서 가장 빠듯한 짝 (장면 검사, 사람이 읽는 글)"""
    slack_mm: float | None = None
    """그 짝의 남는 거리 [mm] (거리 - 여유)"""
    why: str | None = None
    """지나지 않는 까닭 (사람이 읽는 글)"""


class Checked(Message):
    """사슬 물음의 답."""

    passed: bool
    """모든 걸음이 지난다"""
    steps: list[StepChecked]
    """걸음마다의 답: 첫 막힘까지 (막힌 걸음이 마지막이다)"""


class Ik(Ask):
    """IK 물음 (horibot 0055의 1, UR의 get_inverse_kin): 끝점 자세의 관절 한계 안 해를 기준 자세에 가까운 차례로 묻는다.
    장면은 보지 않고, 움직이지 않으며 조종권 없이 묻는다. 다른 팔 꼴로 가려면 그 해를 `ToPose`의 기준으로 준다. 답은
    `Solved`다."""

    pose: Pose
    """끝점 자세 (셀 좌표계)"""
    near_deg: Joint6 | None = None
    """기준 자세 [°]. 없으면 지금 자세 (줄에 선 이동이 있으면 그 끝)"""
    every: bool = False
    """관절 한계 안의 해를 모두. 거짓이면 가장 가까운 해 하나 (UR과 같다)"""


class Solved(Message):
    """IK 물음의 답."""

    q_deg: list[Joint6]
    """관절 한계 안의 해 [°]: 기준 자세에 가까운 차례 (관절마다 각 차의 제곱 합). 첫 해가 이동이 쓰는 해다. 닿지
    않으면 빈 목록"""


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
    q_deg: list[float | None] | None = None
    """관절 각 J1 ~ J6 [°]: IK 해를 지금 자세와 견줄 때 쓴다. 읽지 못한 관절은 없다"""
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

    def __init__(self, cause: StopCause, during: Ask, detail: str | None = None) -> None:
        super().__init__(f"{cause}: {type(during).__name__}" + (f" ({detail})" if detail else ""))
        self.cause: StopCause = cause
        self.during = during
        """끝나지 못한 물음"""
        self.detail = detail
        """로봇이 알린 까닭 (사람이 읽는 글). 모르면 없다"""


class Blocked(Exception):
    """막힘: 장면이나 컨트롤러가 이동을 막아 움직이지 않았다 (길이 없음 포함). 흐름은 다른 풀이나 다음 과녁으로 간다.
    실행기가 그 물음 자리에서 던진다."""

    def __init__(
        self,
        during: Ask,
        why: str,
        *,
        arm: str | None = None,
        other: str | None = None,
        distance_mm: float | None = None,
        along: float | None = None,
    ) -> None:
        super().__init__(f"막힘 {type(during).__name__}: {why}")
        self.during = during
        self.why = why
        """까닭 (사람이 읽는 글)"""
        self.arm = arm
        """막힌 팔 쪽 (부품 이름이나 붙인 물체). 모르면 없다"""
        self.other = other
        """막은 짝. 모르면 없다"""
        self.distance_mm = distance_mm
        """그 짝까지의 거리 [mm] (겹쳤으면 0)"""
        self.along = along
        """길의 어디 (0 ~ 1)"""


class Refused(Exception):
    """받지 않음: 로봇 모듈이 물음을 받지 않아 움직이지 않았다 (조종권 없음, 잠금, 틀린 값, 받을 수 없는 상태).
    실행기가 그 물음 자리에서 던진다."""

    def __init__(self, during: Ask, code: str, detail: str | None) -> None:
        super().__init__(
            f"받지 않음 {type(during).__name__}: {code}" + (f" ({detail})" if detail else "")
        )
        self.during = during
        self.code = code
        """갈래 (버스 답의 갈래: no_control, locked, bad_value, bad_state, failed)"""
        self.detail = detail
