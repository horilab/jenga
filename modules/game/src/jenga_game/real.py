"""실물 묶음의 답 (2026-12-12): 게임 흐름의 물음을 horibot 로봇 모듈과 보기 모듈에 버스로 묻는다.

- 로봇 물음(`horilab_robot`)은 버스 어댑터(`BusRobot`)가 로봇 모듈에 보낸다.
- 보라(`Look`)는 보기 모듈(`python -m jenga_perception`)에 버스로 묻는다 (`jenga_msgs.look_key`). 보기 모듈이 거절하거나
  상한 안에 답하지 않으면 `LookFailed`다.
- 탑 자리 옮기기(`PlaceTower`): 표의 자세마다 로봇 모듈의 FK로 끝점 자세를 받아, 표를 셈한 탑 자리(`made.tower`)에서
  찾은 탑 자리로 탑이 옮겨진 만큼 옮기고(`carried`), IK에 표의 관절 각을 기준 자세로 물어 다시 넣는다 (UR의 qnear: 팔
  꼴을 지킨다). 탑에 대한 자세가 그대로라 관절은 조금만 바뀐다 (12-12 리허설: 젠가 쪽 공식으로 다시 셈한 출발 자세는
  표가 고른 손가락·쪽과 달라 93개 가운데 44개가 팔 꼴이 30° 넘게 바뀌어 빠졌다). 해는 기준에 가까운 차례로 보고, 어느
  관절이든 SHAPE_DEG 넘게 바뀐 해는 버리고, 지금 자세에서 그 자세로 가는 길을 찾아 부딪힘을 검사한다 (12-12 리허설:
  다시 푼 잡기 출발 자세에서 위팔과 D405가 4.9 mm라 여유 5 mm에 막혔다). 장면에는 찾은 자리의 탑이 이미 들어 있다
  (게임이 묻기 전에 넣는다). 지난 해가 없으면 그 이름을 뺀다. 탑을 따르지
  않는 자세(대기, 집는 자리 보기, 처음 쌓기 출발)는 그대로 둔다. 판마다 표 전체를 몇 분씩 다시 셈하지 않는다 (2026-12-12
  사용자).
- 화면 물음은 화면이 아직 게임에 붙지 않아 기본 답을 낸다 (`ScreenDefaults`): 판 시작은 띄울 때 고른 규칙 묶음과 먼저
  두는 쪽, 수 확인은 "옮겼다", 떨어진 블록은 "차례였던 쪽 모름", 무너짐 알림은 없음. 사람 차례 끝은 펜던트·게임패드의 잠금
  풀기다 (로봇 모듈).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import zenoh
from horibot_bus import bus

from horilab_msgs import Ask, Pose
from horilab_robot.bus import BusRobot, to_bus_pose
from jenga_msgs import (
    CheckCollapse,
    Collapse,
    ConfirmFallen,
    ConfirmMove,
    FallenConfirmed,
    GameStart,
    Look,
    MoveConfirmed,
    PlaceTower,
    PoseTable,
    Seen,
    Side,
    StartGame,
    TowerPlaced,
    look_key,
)
from jenga_skills import LookFailed
from jenga_skills.names import pose_kind
from jenga_tower import JengaParams, carried
from jenga_tower.params import TowerPlace

MM = 1e-3
LOOK_TIMEOUT_S = 120.0
"""보기 모듈의 답을 기다리는 상한 [s]: 버티기(장 몇 장) + 분할 모델 + 상자 맞추기"""


SHAPE_DEG = 30.0
"""탑 자리를 옮긴 출발 자세의 IK 해가 표의 관절 각에서 어느 관절이든 이만큼 [°] 넘게 바뀌면 팔 꼴이 뒤집힌 해로 보고 쓰지
않는다 (표의 자세는 셈할 때 부딪힘 검사를 지난 꼴이다)"""


class Ik(Protocol):
    """로봇 모듈의 IK, 길 보기, 응용 자세 넣기 (`horibot_bus.robot.Robot`)."""

    def ik(
        self, pose: bus.Pose, *, near_deg: list[float] | None = None, every: bool = False
    ) -> list[list[float]]: ...

    def fk(self, q_deg: list[float]) -> bus.Pose: ...

    def path(
        self,
        to: bus.JointsGoal | bus.PoseGoal | bus.NamedGoal,
        *,
        start: bus.JointsGoal | bus.NamedGoal | None = None,
        search: bool = True,
        fingers_mm: float | None = None,
    ) -> tuple[bus.PathAnswer, str | None]: ...

    def pose_set(self, name: str, q_deg: list[float] | None = None) -> object: ...


def _clear(robot: Ik, q_deg: list[float], fingers_mm: float | None = None) -> bool:
    """지금 자세에서 그 관절 각으로 갈 수 있는지 (움직이지 않고 길을 본다): 끝 자세는 로봇 자신·책상·벽·장면과 모든 여유를
    지켜야 한다. 길 찾기로 묻는다: 로봇 모듈의 찾기는 끝 자세의 여유를 따로 보고 곧은 길부터 본다. 찾지 않는 길 보기는
    길 전체를 한 번에 보며 시작 자세에서 이미 여유 안인 짝을 끝까지 봐줘서 쓰지 않는다 (12-12 리허설: 보기 자세에서 다시
    푼 밀기 출발 자세의 D405 선 ↔ D405 4.7 mm(여유 5 mm)가 지나 밀러 갈 때 막혔다. 시작과 끝을 같은 자세로 준 길 보기도
    같은 까닭으로 위팔 ↔ D405 4.9 mm가 지났다). 손가락은 그 자세에서 쓰는 폭으로 본다 (`fingers_mm`, 없으면 지금 폭:
    12-12 리허설 16에서 다 벌린 손가락으로 본 놓기 출발 자세가 탑 맨 위층 여유에 걸려 빠졌다. 놓을 때는 블록을 쥐어 닫혀
    있다)."""
    found, _ = robot.path(bus.JointsGoal(q_deg=q_deg), search=True, fingers_mm=fingers_mm)
    return found.found


def fingers_for(params: JengaParams, name: str) -> float | None:
    """그 자세에서 쓰는 손가락 폭 [mm]: 밀기 출발은 미는 열림, 잡기 출발은 무는 열림, 놓기 출발은 블록을 쥔 폭, 그리퍼 톡
    자세는 톡 열림. 그 밖은 None(지금 폭)이다."""
    kind = pose_kind(name)
    if kind == "push":
        return params.push.open / MM
    if kind == "grab":
        return params.extract.open / MM
    if kind == "place":
        return params.block.thickness / MM
    if kind == "tap":
        return params.tap.open / MM
    return None


FIXED = ("jenga/대기", "jenga/보기/집는자리", "jenga/쌓기/")
"""탑을 따르지 않는 자세 (이름이 이것으로 시작한다): 대기, 집는 자리 보기, 처음 쌓기 출발"""
TABLE_TOWER = re.compile(r"\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)")


def table_place(table: PoseTable, layers: int) -> TowerPlace | None:
    """표를 셈한 탑 자리 (`made.tower`: "x y yaw, 틈 …" [mm, mm, °], horibot `studies/jenga.py`의 `export_poses`)."""
    found = TABLE_TOWER.match(table.made.get("tower", ""))
    if found is None:
        return None
    x, y, yaw = (float(v) for v in found.groups())
    return TowerPlace(center=(x * 1e-3, y * 1e-3), yaw=math.radians(yaw), layers=layers)


def place_poses(params: JengaParams, table: PoseTable, place: TowerPlace, robot: Ik) -> TowerPlaced:
    """찾은 탑 자리로 표의 자세를 옮겨 로봇 모듈에 다시 넣는다. 표에 탑 자리가 없으면 옮기지 않는다."""
    old = table_place(table, params.tower.layers)
    if old is None:
        return TowerPlaced(kept=sorted(table.poses_deg))
    D = carried(old, place)
    kept: list[str] = []
    dropped: list[str] = []
    for name, q_deg in sorted(table.poses_deg.items()):
        if name.startswith(FIXED):
            kept.append(name)
            continue
        here = robot.fk(list(q_deg))
        T = D @ Pose(xyz_mm=list(here.xyz_mm), quat_xyzw=list(here.quat_xyzw)).to_matrix()
        solutions = robot.ik(to_bus_pose(Pose.from_matrix(T)), near_deg=list(q_deg), every=True)
        good = next(
            (
                q
                for q in solutions
                if max(abs(a - b) for a, b in zip(q, q_deg, strict=True)) <= SHAPE_DEG
                and _clear(robot, list(q), fingers_for(params, name))
            ),
            None,
        )
        if good is None:
            dropped.append(name)
            continue
        robot.pose_set(name, list(good))
        kept.append(name)
    return TowerPlaced(kept=kept, dropped=dropped)


@dataclass
class ScreenDefaults:
    """화면이 게임에 붙기 전의 화면 물음 기본 답 (0005의 화면 단계가 붙으면 버스로 묻는다)."""

    rules: str
    first: Side
    now_ms: Callable[[], int]
    asked: list[Ask] = field(default_factory=list)

    def answer(self, q: Ask) -> object | None:
        if isinstance(q, StartGame):
            self.asked.append(q)
            return GameStart(rules=self.rules, first=self.first, t_ms=self.now_ms())
        if isinstance(q, ConfirmMove):
            self.asked.append(q)
            return MoveConfirmed(moved=True)
        if isinstance(q, ConfirmFallen):
            self.asked.append(q)
            return FallenConfirmed(during=None)
        if isinstance(q, CheckCollapse):
            return Collapse(t_ms=None)
        return None


class RealAnswers:
    """실물 묶음에서 흐름의 물음에 답한다 (정책 물음은 게임 모듈이 정책 실행기로 먼저 보낸다)."""

    def __init__(
        self,
        session: zenoh.Session,
        app: str,
        bot: BusRobot,
        robot: Ik,
        table: PoseTable,
        params: JengaParams,
        screen: ScreenDefaults,
        *,
        look_timeout_s: float = LOOK_TIMEOUT_S,
    ) -> None:
        self.session = session
        self.app = app
        self.bot = bot
        self.robot = robot
        self.table = table
        self.params = params
        self.screen = screen
        self.look_timeout_s = look_timeout_s

    def answer(self, q: Ask) -> object:
        if isinstance(q, Look):
            return self.look(q)
        if isinstance(q, PlaceTower):
            place = TowerPlace(
                center=(q.center_mm[0] * 1e-3, q.center_mm[1] * 1e-3),
                yaw=math.radians(q.yaw_deg),
                layers=self.params.tower.layers,
            )
            return place_poses(self.params, self.table, place, self.robot)
        reply = self.screen.answer(q)
        if reply is not None:
            return reply
        return self.bot.answer(q)

    def look(self, q: Look) -> Seen:
        replies = self.session.get(
            look_key(self.app), payload=q.model_dump_json(), timeout=self.look_timeout_s
        )
        for reply in replies:
            if reply.ok is not None:
                return Seen.model_validate_json(reply.ok.payload.to_bytes())
            raise LookFailed(
                reply.err.payload.to_string()
                if reply.err is not None
                else "보기 모듈의 답이 틀렸다"
            )
        raise LookFailed(
            f"보기 모듈이 {self.look_timeout_s:g}초 안에 답하지 않았다 ({q.view} {q.what})"
        )
