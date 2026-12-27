"""맨 손가락으로 빼서 탑 위에 놓기 (갈래 007, 2026-12-22): 실물 기록에서 잰 틀림에 맞춘 게임.

실물에서 빼기와 놓기는 아직 한 번도 돌지 않았다 (12-13까지 물기에서 멈췄다). 12-12·13 실물 판의 기록에 지금 값을 대 보니 그대로는
빼지도 놓지도 못할 까닭이 넷이라, 이 갈래에서만 고쳐 쓴다 (`ToolGame`, `put_down`, `real_params`). 실물에서 되면 제자리
(`jenga_tower.top`, `jenga_skills.top`, params)로 옮긴다.

1. 부하 지킴이: 빈 공중에서 곧게 15 ~ 67 mm 가기만 해도 관절 부하가 출발 때보다 7.6 ~ 12.4 % 바뀐다. 빼기는 8 %에 서게 되어 있어
   빼다가 서서 블록을 놓고, 놓기는 10 %에 서게 되어 있어 공중에서 선다. → 빼기 25 %(부딪힘만 막는 그물), 놓기는 닿기 직전 12 mm만
   13 %로 보고 같은 높이에서 두 번 서야 닿은 것으로 본다 (`touch_down`).
2. 놓을 자리: 어느 자리든 탑 밖으로 35 mm 나오게 놓아 무게 중심이 받침 끝에서 1.2 ~ 5.4 mm 안이다 (실물에서 본 블록으로 셈). 실물
   팔은 3 ~ 8 mm 틀렸다. → 자리마다 무게 중심이 든 길이와 그리퍼가 탑에서 떨어진 길이가 같게 놓는다 (`overhang_mm`).
3. 탑의 높이: 사진으로 읽은 블록 높이는 ±3 mm, 어떤 보기에서는 6 mm까지 틀리고, 셈의 층 두께 18 mm는 실제(18.17)보다 얇아 13층에서
   2.2 mm 낮다. → 높이는 층 수 × 잰 두께로 둔다 (`ToolGame.leveled`). 12-08 실물 쌓기에서 이 셈과 닿은 높이는 0.2 ~ 0.6 mm 안이었다.
4. 민 뒤 다시 보기: 밀며 잰 블록 자리를 한 장 사진의 틀린 자리가 덮을 수 있다. → 네 곳에서 탑이 옮겨졌는지만 본다
   (`ToolGame.recheck`). 실물 아홉 판에서 네 곳으로 찾은 탑 자리는 아홉 곳을 다 본 것과 0.8 mm·0.5° 안이다.

탑 속의 헛것 (12-22 실물 판 1): 사진 한 장이 9·10층 속에 기운 블록 둘을 냈다. 겹침 거르기(`jenga_tower.tower_state`)는 이번에 본
블록하고만 견주는데, 그 자리는 이번에 못 봐 믿던 블록으로 둔 곳이라 지나갔다. → 믿는 탑의 블록 속에 든 것은 버린다 (`buried`).
제자리는 `jenga_tower.believe`다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import replace
from itertools import islice

import numpy as np
from numpy.typing import NDArray
from tower_aim import (  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
    Found,
    behind,
)
from tower_grip import Eyes, Puller  # pyright: ignore[reportMissingImports]
from tower_grip import pull_out as pull_seeing  # pyright: ignore[reportMissingImports]
from tower_near import Carrier  # pyright: ignore[reportMissingImports]
from tower_tuck import tuck_in  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Blocked,
    Chain,
    Checked,
    Contact,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Margin,
    Moved,
    Named,
    PathTo,
    ReadState,
    RobotState,
    ToPose,
)
from jenga_game.game import LOOK_AGAIN_VIEWS, OUT_ACROSS_MM, OUT_ALONG_MM, _Game
from jenga_msgs import Block, TowerState
from jenga_skills import (
    TOUR_MARGINS,
    TOWER,
    LookFailed,
    go_wait,
    grab_start,
    look,
    place_start,
    place_tool,
    slot_name,
)
from jenga_skills.scene import game_scene
from jenga_skills.top import HOVER, RETREAT_CLEAR
from jenga_tower import (
    JengaParams,
    TopSpot,
    TowerGeometry,
    Z,
    locate_tower,
    moved,
    moved_by,
    top_spots,
)

F = NDArray[np.float64]
MM = 1e-3

# ---- 실물에 맞춘 값 ----
PULL_GUARD_PERCENT = 25.0
"""빼는 동안의 지킴이: 부딪힘만 막는 그물이다. 블록 하나의 마찰은 팔 부하로 느껴지지 않는다 (12-12·13 빈 공중에서 12.4 %까지 바뀜)"""
PULL_MM_S = 20.0
"""물러 들어가고 빼는 빠르기. 실물은 속도 비율 50 %라 10 mm/s다 (반으로 두었더니 블록마다 10초를 더 썼다)"""
PULL_CLEAR_MM = 10.0
"""다 뺀 블록의 안쪽 끝이 탑 면에서 떨어지는 길이"""
TURN_DEG = 10.0
"""무는 도구를 손등이 탑에서 멀어지는 쪽으로 돌리는 각. 곧게 물면 손목 관절(J5)이 0°에 가까워, 탑이 옆으로 4 mm나 1.5°만 달라도 11·9·7층
가운데를 무는 직선에서 풀이가 끊긴다 (탑 자리 12곳 가운데 4곳, 12-23 시뮬레이션 컨트롤러에 물음). 6 ~ 14° 돌리면 12곳 다 된다. 손등이 멀어져
나와 있어야 하는 길이는 31.8에서 25.2 mm로 줄고, 놓을 때 그리퍼는 6.4 mm 더 떨어진다. 15°부터는 가운데 자리에 놓는 길이 막힌다"""
NEED_MM = 26.0
"""맨 손가락으로 물어 빼려면 나와 있어야 하는 길이 (끝에서 9 mm를 `TURN_DEG` 돌려 물 때). 이보다 짧으면 물러 들어가는 그리퍼 몸(랙 집)이
아래층 블록에 걸린다: 11층과 10층 가운데 둘 다 25.2 mm부터 된다 (12-23 시뮬레이션 컨트롤러에 물음, 실물 탑 자리. 곧게 물면 31.8)"""
REAL_THICKNESS_MM = 18.17
"""잰 블록 두께의 평균 (0006의 배경, 12-08 실물 쌓기에서 쓴 값)"""
SUPPORT_MM = 4.0
"""받치는 면의 높이가 층 두께 18 mm로 셈한 놓을 높이와 이만큼 안이면 받친다고 본다 (18.17 mm면 13층 위에서 2.2 mm 높다)"""

# ---- 놓을 자리 ----
FINGER_MM = 6.5
"""무는 가운데에서 탑 쪽으로 손가락이 나온 길이 (12-22 시뮬레이션 로봇의 부딪힘 검사로 잰 것: 틈 = 나옴 − 무는 자리 − 이 값)"""
HOUSING_MM = 12.0
"""그리퍼 랙 집이 나온 길이 (같은 재기, TURN_DEG만큼 돌려 물었을 때. 곧게 물면 18.4): 가운데 자리와, 옆 자리를 탑 위를 지나 들어가 놓을 때"""
FLUSH_MM = 14.0
"""아래 새 층의 끝이 이만큼까지만 나와 있으면 위층의 옆 자리에 탑 바깥에서 들어간다: 그때 그리퍼 몸은 탑 옆면에서 20 mm 넘게 떨어져 있다"""
FOLLOW_MM = 2.0
"""맨 위층이 제자리에서 이만큼 넘게 끌려가 있으면 놓을 자리도 그만큼 옮긴다 (그 안은 본 자리의 흔들림이다)"""
PLACE_TRIES = 3
LEAST_MM, SAFE_MM = 3.5, 5.0
"""놓을 자리의 여유 (무게 중심이 받침 끝에서 든 깊이). LEAST_MM가 안 되는 자리에는 놓지 않는다. SAFE_MM가 안 되는 자리는 위층의 넉넉한 자리
다음이고, 넉넉한 자리를 재지 않고 놓아 보는 것보다도 뒤다. 실물에서 잰 틀림을 넣은 12-23 리허설 스무 판에서 78번 놓으니 여유는 놓으면서 가운데
1.5, 크게는 5.7 mm 줄었다. 셈한 여유가 3.4 mm까지인 넷은 다 떨어졌고, 3.5 mm부터인 74번은 하나도 떨어지지 않았다. 다른 데가 다 막혔을 때 2.5 mm인
자리에 놓아 본 것도 떨어졌다 (12-24 리허설 l1)"""

# ---- 놓기 전에 가까이서 재기 ----
PEEKS_MM = ((45.0, 15.0), (45.0, 75.0), (45.0, 60.0))
"""재러 먼저 서는 곳, 차례대로 해 본다: (든 블록과 탑의 틈, 내려놓을 자리 위에 뜬 곳보다 낮은 양). 뜬 곳에서는 카메라가 탑에 너무 가깝고, 든
블록이 화면 가운데 띠를 가린다. 블록을 받칠 층은 15 mm 낮게 서면 그 띠 밑으로, 75 mm 낮게 서면 띠 위로 두 모서리가 다 보인다.
- 보이나: 손으로 쌓은 만큼 흩뜨린 탑이 옆과 앞뒤로 9 mm까지 벗어난 장을 실물만큼 못 보는 카메라로 그려 48번 재면, 첫 자리에서 13층의 두
  모서리가 47번 읽혔고 옆 틀림은 0.9, 앞뒤는 0.8 mm까지였다. 둘째 자리는 46번에 1.1, 0.6 mm다. 60 mm 낮게 서면 13층은 모서리 하나만
  보이거나 (넷에 셋) 다 가린다. 틈이 55 mm면 반만 읽혔다 (12-23)
- 15층에 놓을 때 받치는 것은 먼저 놓은 블록들이라 하나하나 따로 벗어나 있다: 그 가운데 문 끝 쪽 블록과 1.8 mm까지 달랐다
- 설 수 있나: 시뮬레이션 로봇에 탑 자리 다섯 곳마다 물으니, 놓을 수 있는 자리는 첫 자리와 셋째 자리에 다 설 수 있었다. 둘째 자리는 도구가
  로봇 쪽을 보고 놓을 때 위팔이 손목에 걸려 다섯 가운데 셋은 못 섰다 (12-23)
- 카메라에서 탑까지: TURN_DEG만큼 돌려 물었으면 112 ~ 160 mm다. 곧게 물었으면 99 mm라 실물 카메라가 못 읽어, 읽힐 만큼 더 물러난다
  (`tower_aim.behind`)"""
AIMS = 2
"""재러 서는 곳의 수: 한 곳에서 받칠 층을 다 못 읽으면 다른 곳에서 한 번 더 재어 합친다"""
SURE_TRIES = 5
"""탑을 재러 설 수 있는 자리를 찾아 보는 수"""
CLEAR_MM = 5.0
"""재고 나서 놓을 자리 위로 가는 동안 든 블록과 탑의 틈: 비스듬히 올라가다 먼저 놓은 블록을 스쳤다 (12-23 리허설 g2·g4·g5)"""
BESIDE_CLEAR_MM = 5.0
"""막 뺀 블록의 안쪽 끝이 같은 층의 나와 있는 블록의 끝을 이만큼 지난 뒤에 놓으러 가는 길을 찾는다 (`ToolGame.pull_clear`)"""

# ---- 내려놓기 ----
NEAR_MM, LOW_MM = 7.0, 5.0
"""닿음을 보며 천천히 내려가는 구간: 셈한 높이의 위와 아래 (12-13 실물 팔 높이는 명령에서 1.3 mm 안)"""
FAST_MM_S, SLOW_MM_S = 10.0, 6.0
TOUCH_PERCENT = 13.0
"""닿음으로 보는 부하 바뀜: 12-12·13 실물에서 빈 공중을 5 mm/s 밑으로 간 4초 토막 27개와 8초 토막 9개는 10.8 %까지 바뀌었다.
실물 로봇은 속도 비율 50 %라 (12-12·13도 같다) 천천히 내려가는 것은 3 mm/s이고, 이 구간 12 mm에 4초가 든다"""
TRUST_MM = 2.0
"""셈한 높이에서 이만큼 안에서 걸렸으면 바로 닿은 것으로 본다: 헛걸림이었어도 이만큼 위에서 놓을 뿐이다"""
BACK_MM = 3.0
SAME_MM = 2.0
"""BACK_MM 올라갔다 다시 내려와 이 안에서 또 서면 닿은 것이다"""
TOUCHES = 5
RELIEF_MM = 1.5
"""놓기 전에 닿은 높이에서 들어 올리는 양: 누르는 힘을 뺀다. 누른 채 손가락을 벌리면 탑 밖으로 나온 끝이 눌려 블록이 뒤집힌다"""
NO_TOUCH_MM = 1.0
"""끝까지 닿음을 못 느꼈을 때 놓는 높이 (셈한 높이에서 위로)"""

# ---- 다시 보기 ----
CHECK_VIEWS = ("01", "03", "04", "06")
"""민 뒤 탑이 옮겨졌는지 볼 둘레 자세 (12-12·13 실물 아홉 판: 이 넷으로 찾은 자리가 다 본 것과 0.8 mm·0.5° 안)"""
AGAIN_TURN_DEG = 10.0
"""못 문 뒤 다시 본 블록이 믿는 블록보다 이만큼 넘게 돌아 있으면 그 블록이 아니다"""
READ_MM = 10.0
"""한 번 읽은 블록 자리가 믿던 자리에서 이보다 벗어나야 정말 옮겨진 것으로 본다. 그 안은 읽기의 흔들림이다: 실물 판 열 개에서 213번 읽어 σ 2.1 ~
2.4 mm였고, 10 mm 넘게 벗어난 둘은 정말 밀려 있던 블록과 헛것이다"""
LAYER_READ_MM = 5.0
"""한 층에서 블록 둘 이상이 같은 쪽으로 이만큼 벗어나 읽히면 그 층이 옮겨진 것이다"""
ENOUGH_READ = 4
"""이만큼은 읽어야 이번 보기의 치우침(모든 블록이 같이 벗어난 양)을 뺀다"""
BURIED = 0.5
"""떨어진 블록의 몸이 이 몫 넘게 믿는 탑의 블록 속이면 헛것이다: 블록 둘이 한곳에 있을 수 없다"""
TOP_BURIED = 0.35
"""위에 놓인 블록은 둘레가 비어 있어 더 낮게 둔다 (사진으로 읽은 자리가 3 mm씩 틀려도 나란한 두 블록은 0.3을 넘지 않는다)"""


def real_params(params: JengaParams) -> JengaParams:
    """실물 기록에 맞춘 값으로 바꾼 값 묶음."""
    return replace(
        params,
        extract=replace(
            params.extract,
            guard_load_change_percent=PULL_GUARD_PERCENT,
            speed=PULL_MM_S * MM,
            turn=math.radians(TURN_DEG),
        ),
        top=replace(params.top, support=SUPPORT_MM * MM),
    )


def grip_at(params: JengaParams, from_end_mm: float) -> JengaParams:
    """나온 끝을 블록 끝에서 from_end_mm 자리에서 무는 값 묶음."""
    return replace(params, extract=replace(params.extract, grip_from_end=from_end_mm * MM))


def pull_at(params: JengaParams, out_mm: float) -> JengaParams:
    """out_mm 나와 있는 블록을 다 빼는 값 묶음: 탑 안에 남은 길이보다 PULL_CLEAR_MM 더 뺀다. 표의 47 mm는 도구로 38 mm 민 블록의 것이라,
    사람이 25 mm만 밀어 둔 블록은 끝이 탑 속에 3 mm 남은 채 들어 올려져 탑을 건드린다."""
    left = params.block.length / MM - out_mm
    return replace(params, extract=replace(params.extract, pull=(left + PULL_CLEAR_MM) * MM))


def facing(geom: TowerGeometry, tool_axis: F) -> F:
    """도구 축이 향하는 쪽에 가장 가까운 탑 면의 안쪽 방향 (단위, 수평)."""
    ways = [axis * s for axis in (geom.axis(1), geom.axis(2)) for s in (1.0, -1.0)]
    return max(ways, key=lambda way: float(way @ tool_axis))


def reach_back(boxes: list[F], half_m: F, d: F) -> float:
    """블록들의 가장 앞(d의 반대쪽) 자리 [m]."""
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    return min(float(((T[:3, 3] + (signs * half_m) @ T[:3, :3].T) @ d).min()) for T in boxes)


def place_in(geom: TowerGeometry, T: F) -> tuple[float, float]:
    """탑 한가운데에서 본 블록 T의 가운데 [mm]: (제 길이 방향으로, 그 옆으로). 두 방향 모두 셀의 +쪽이 +다."""
    from_center = T[:3, 3] - geom.T_cell_slot(1, 0)[:3, 3]
    layer = 1 if abs(float(T[:3, 0] @ geom.axis(1))) > 0.7 else 2
    ways = []
    for way in (geom.axis(layer), geom.across(layer)):
        k = int(np.argmax(np.abs(way)))
        ways.append(float(from_center @ way) * math.copysign(1.0, way[k]) / MM)
    return ways[0], ways[1]


def slots_of(g: _Game) -> dict[tuple[int, int], F]:
    """믿는 탑의 블록들."""
    return {b.slot.key(): b.pose.to_matrix() for b in g.state.slots if b.slot is not None}


def carrying(g: _Game, layer: int) -> dict[tuple[int, int], F]:
    """믿는 탑의 한 층: 탑의 블록들이나, 그 위에 놓은 블록들."""
    laid = (b.pose.to_matrix() for b in g.state.top)
    on_top = {(layer, 10 + i): T for i, T in enumerate(laid) if layer_of(T) == layer}
    return {k: T for k, T in slots_of(g).items() if k[0] == layer} | on_top


def middle_seen(geom: TowerGeometry) -> int:
    """놓기 앞에서 보이는 탑의 층들 가운데 (여기서 `tower_near.NEAR_LAYERS` 안의 층들을 본다)."""
    return geom.layers - 2


def layer_of(T: F) -> int:
    """본 높이에서 가장 가까운 층."""
    return round(float(T[2, 3]) / (REAL_THICKNESS_MM * MM) + 0.5)


def lying(T: F) -> bool:
    return abs(float(T[2, 2])) > 0.9


def level(T: F, layer: int) -> F:
    """블록 자세를 수평으로 눕히고 높이를 층 수 × 잰 두께로 둔다 (자리와 도는 각은 그대로)."""
    out = np.eye(4)
    x = np.array([T[0, 0], T[1, 0], 0.0])
    out[:3, 0] = x / np.linalg.norm(x)
    out[:3, 1] = np.cross(Z, out[:3, 0])
    out[:2, 3] = T[:2, 3]
    out[2, 3] = (layer - 0.5) * REAL_THICKNESS_MM * MM
    return out


def buried(params: JengaParams, slots: list[Block], block: Block) -> float:
    """블록 몸 가운데 탑의 블록(slots) 속에 든 몫: 몸을 고르게 나눈 점 가운데 어느 블록 속에 든 것. 블록 사이 틈의 점은 속으로 센다."""
    size = np.array([params.block.length, params.block.width, params.block.thickness])
    cells = [(np.arange(n) + 0.5) / n - 0.5 for n in (15, 5, 5)]
    grid = np.stack(np.meshgrid(*cells, indexing="ij"), axis=-1).reshape(-1, 3) * size
    T = block.pose.to_matrix()
    points = grid @ T[:3, :3].T + T[:3, 3]
    inside = np.zeros(len(points), dtype=bool)
    for slot in slots:
        S = slot.pose.to_matrix()
        local = (points - S[:3, 3]) @ S[:3, :3]
        inside |= np.all(np.abs(local) <= size / 2 + params.stack.gap, axis=1)
    return float(inside.mean())


def from_outside(index: int, sign: int, eta: int, first: bool = True) -> bool:
    """옆 자리를 탑 바깥에서 들어가 놓는다: 탑 가까이 오는 것이 손가락뿐이다. 새로 짓는 첫 층(first)에서만 그렇다: 그 위층은 바깥에도
    아래 블록이 나와 있어, 그리퍼 몸이 그 위로 온다 (12-23 리허설: 2.0 mm로 막혔다)."""
    return first and index != 0 and eta * sign * index < 0


def overhang_mm(params: JengaParams, outside: bool) -> float:
    """문 끝이 탑 밖으로 나오게 놓는 길이: 무게 중심이 탑 안으로 든 길이(블록 반 − 나옴)와 그리퍼가 탑에서 떨어진 길이(나옴 − 무는
    자리 − 그리퍼가 나온 길이)를 같게 둔다. 팔이 어느 쪽으로 틀려도 같은 만큼 견딘다."""
    half, grip = params.block.length / 2 / MM, params.extract.grip_from_end / MM
    return (half + grip + (FINGER_MM if outside else HOUSING_MM)) / 2


def top_drift(geom: TowerGeometry, state: TowerState) -> F:
    """맨 위층이 제자리에서 끌려간 양 (블록들의 가운데 값) [m, 셀의 x, y, 0]."""
    off = [
        b.pose.to_matrix()[:3, 3] - geom.slot_center(*b.slot.key())
        for b in state.slots
        if b.slot is not None and b.slot.layer == geom.layers
    ]
    return np.median(off, axis=0) * (1.0, 1.0, 0.0) if off else np.zeros(3)


class NewLayer(TowerGeometry):
    """새로 짓는 층의 자리: 맨 위층이 끌려간 만큼 같이 옮기고, 셋을 벌려 놓는다. 옆 블록은 안쪽 이웃에 닿기까지와 무게 중심이 탑 옆면에 오기까지의
    한가운데, 가운데 블록은 먼저 놓인 두 블록의 한가운데다: 어느 것이나 옆으로 6.2 mm까지 틀려도 된다. 설계한 자리는 셋이 틈 없이 붙어(±25 mm)
    1 mm만 안쪽으로 놓여도 셋째가 들어갈 곳이 없고, 3 mm만 벌리면 실물처럼 틀리는 팔이 셋째를 옆 블록에 걸쳐 떨어뜨린다 (12-23 리허설 k3,
    e2·e4·e5)."""

    def __init__(self, params: JengaParams, state: TowerState) -> None:
        super().__init__(params)
        drift = top_drift(TowerGeometry(params), state)
        self.center = self.center + drift * (np.linalg.norm(drift) > FOLLOW_MM * MM)
        self.laid: dict[int, list[float]] = {}
        """층마다 그 층의 길이 방향으로 누운 블록의 옆 자리 (탑 가운데에서) [m]"""
        for block in state.top:
            T = block.pose.to_matrix()
            layer = layer_of(T)
            if lying(T) and layer > self.layers and abs(float(T[:3, 0] @ self.axis(layer))) > 0.9:
                side = float((T[:3, 3] - self.center) @ self.across(layer))
                self.laid.setdefault(layer, []).append(side)

    def slot_center(self, layer: int, index: int) -> F:
        at = super().slot_center(layer, index)
        if layer <= self.layers:
            return at
        return at + self.across(layer) * (self.aside(layer, index) - self.block.width * index)

    def T_cell_slot(self, layer: int, index: int, protrusion: float = 0.0) -> F:
        sign = int(np.sign(protrusion))
        return super().T_cell_slot(layer, index, protrusion + sign * self.beyond(layer, sign))

    def beyond(self, layer: int, sign: int) -> float:
        """바로 아래 새 층의 옆 블록이 탑 옆면보다 sign 쪽으로 더 나와 있는 길이 [m]. 그만큼 더 나오게 놓는다: 그리퍼의 틈과 무게 중심의
        여유가 첫 새 층과 같아진다 (그대로 두면 틈이 2 mm라 막힌다, 12-23 리허설 n3·n4)."""
        side = float(self.across(layer - 1) @ self.axis(layer)) * sign
        edges = [u * side + self.block.width / 2 for u in self.laid.get(layer - 1, [])]
        return max([0.0, *(edge - self.block.length / 2 for edge in edges)])

    def aside(self, layer: int, index: int) -> float:
        """그 자리의 블록 가운데가 탑 가운데에서 옆으로 간 거리 [m]."""
        wide, edge = self.block.width, self.block.length / 2
        laid = self.laid.get(layer, [])
        if index:
            inner = max((u * index for u in laid if abs(u) < wide / 2), default=0.0)
            return index * (inner + wide + edge) / 2
        low = max((u for u in laid if u < 0.0), default=None)
        high = min((u for u in laid if u > 0.0), default=None)
        if low is not None and high is not None:
            return (low + high) / 2
        if low is None and high is None:
            return 0.0
        beside = high if high is not None else -(low or 0.0)
        # 하나만 놓여 있으면, 그것과의 틈이 남은 옆 자리의 여유와 같아지게 비켜선다
        away = max((wide + edge - 2 * beside) / 3, 0.0)
        return -away if high is not None else away


class Fallen(Exception):
    """블록을 놓으려는데 탑이 서 있지 않다: 놓으면 공중에서 떨어뜨린다."""


class ToolGame(_Game):
    """차례를 사람에게 넘기지 않는 게임 (놓은 뒤 대기 자세로 가고, 탑은 다음 둘러보기가 본다). 놓을 자리·내려놓기·탑 높이는 실물
    기록에 맞춘 것이다 (위)."""

    see: Callable[[str], None] = staticmethod(lambda tag: None)
    """손목 장을 남긴다 (놓기를 보며 고칠 때 쓸 데이터)"""
    say: Callable[[str], None] = staticmethod(lambda text: None)
    aim: Callable[[F, Carrier, Found | None], Found | None] = staticmethod(
        lambda d, under, before: None
    )
    """탑 앞에 선 채, 탑이 믿는 자리에서 벗어나 보이는 양을 잰다 (`tower_aim.Aim.look`): (도구가 보는 탑 면의 안쪽, 블록을 받칠 층, 앞 자리에서
    잰 것)"""
    aimed: Callable[[F, Carrier, Found | None], None] = staticmethod(lambda d, under, found: None)
    """다 보고 난 뒤 한 번: 탑이 얼마나 벗어나 있다고 볼지 정해, 그 뒤의 움직임을 그만큼 옮긴다 (`tower_aim.Aim.settle`)"""
    nearly = True
    """거짓이면 놓기 전에 재러 서지 않는다"""
    eyes: Eyes | None = None
    """무는 동안 보는 눈 (`push_tower.ToolArm`). 없으면 전처럼 셈한 자리로 물어 뺀다"""
    puller: Callable[[tuple[int, int], float, float], Puller] | None = None
    """문 블록을 어떻게 당길지 고르는 쪽 (`push_tower.learned_puller`). 없으면 `tower_grip.pull_out`의 규칙이다"""
    light: bool = False
    """참이면 탑 속에서는 블록을 약하게 문다 (`tower_grip.nip`)"""
    tucks: bool = False
    """참이면 놓은 블록의 나온 끝을 밀어 넣는다 (`tower_tuck`)"""
    left_in: frozenset[tuple[int, int]] = frozenset()
    """빼다가 위층이 끌려와 그 자리에 두고 물러난 블록"""
    _deep: tuple[tuple[object, ...], dict[int, list[TopSpot]]] | None = None
    """놓을 자리를 셈한 상태와 그 답 (도구 축마다)"""

    def end_turn(self) -> Steps[bool]:
        yield from go_wait()
        return True

    # ---- 빼기 ----

    def sees_tower(self, layer: int, index: int, sign: int, eta: int) -> bool:
        """그 도구 축으로 물 때 카메라가 탑 쪽에 온다: 블록의 옆면과 위아래층이 보인다 (바깥쪽이면 그리퍼 몸통에 가린다)."""
        at = self.tcps.get(grab_start(layer, index, sign, eta))
        return at is None or float(at.to_matrix()[:3, 1] @ self.geom.axis(layer)) * sign < 0.0

    def extract(self) -> Steps[None]:
        """다 민 블록의 나온 끝을 물어 뺀다 (`_Game.extract`와 같은 차례). 눈이 있으면 옆면을 읽어 손을 맞춘 뒤 물고, 위층이 따라오는지 보며
        조금씩 뺀다 (`tower_grip.pull_out`)."""
        if self.eyes is None:
            yield from super().extract()
            return
        assert self.pending is not None
        layer, index, sign = self.pending
        key = (layer, index)
        ways = [eta for s, eta in self.reach.ways(layer, index) if s == sign]
        T = yield from self.block_pose(key, sign, "out_end")

        def lands(eta: int) -> bool:
            """그 도구 축으로 물면 놓을 자리가 있다."""
            held = self.expected_held(layer, index, sign, eta, T)
            return any(self.place_options(held, eta))

        first = next((e for e in ways if lands(e) and self.sees_tower(layer, index, sign, e)), None)
        first = next((e for e in ways if lands(e)), ways[0]) if first is None else first
        etas = [first, *(e for e in ways if e != first)]
        slots = {
            b.slot.key(): b.pose.to_matrix()
            for b in self.state.slots
            if b.slot is not None and b.slot.key() != key
        }
        beside = [slot_name(*k) for k in slots if abs(k[0] - layer) <= 1]
        laid = [b.pose.to_matrix() for b in self.state.top]
        others = slots | {(layer_of(B), 10 + i): B for i, B in enumerate(laid)}
        inside = self.p.extract.pull / MM - PULL_CLEAR_MM
        missed = False
        for _ in range(self.p.extract.retries + 1):
            if not etas:
                break
            if missed:  # 못 문 뒤에는 나온 끝을 다시 본다
                again = yield from self.look_again(key, sign)
                T = T if again is None else again
            self.eta = eta = etas[0]
            # 물다 서서 이어 가면(`recover`) 문 관계를 모른다: 출발 자세로 셈한 관계를 먼저 둔다
            self.held = self.expected_held(layer, index, sign, eta, T)
            name = slot_name(layer, index)
            try:
                pull = yield from pull_seeing(
                    self.p,
                    self.geom,
                    key,
                    sign,
                    eta,
                    T,
                    name,
                    beside,
                    others,
                    inside,
                    self.eyes,
                    self.puller,
                    light=self.light and not missed,  # 약하게 물다 놓친 블록은 꽉 문다
                )
            except Blocked as error:
                if (yield from self.still_holding()):
                    raise  # 문 뒤에 막혔다: 쥔 채로 다른 길을 찾지 않는다
                self.report.blocked.append(f"빼기 {layer}층 {index:+d} 옆{eta:+d}: {error}")
                self.grab_blocked.add((layer % 2, index, sign, eta))
                etas.pop(0)
                continue
            if pull.outcome == "held":
                self.held = pull.held
                self.took(key)
                return
            if pull.outcome == "stuck":
                if pull.left:
                    self.left_in |= {key}
                break
            missed = True
        self.pending = self.held = None
        if not self.engine.may_abandon(self.turn):
            self.lose("robot", "stuck")

    # ---- 믿는 탑 ----

    def top_drift(self) -> F:
        return top_drift(self.geom, self.state)

    def leveled(self, state: TowerState) -> TowerState:
        """블록의 높이를 층 수 × 잰 두께로, 기울기를 수평으로 둔다 (자리와 도는 각은 본 것 그대로)."""

        def flat(block: Block, layer: int) -> Block:
            T = level(block.pose.to_matrix(), layer)
            return block.model_copy(update={"pose": Pose.from_matrix(T)})

        top = []
        for block in state.top:
            T = block.pose.to_matrix()
            # 눕혀 놓은 블록만: 세운 블록은 본 그대로 둔다
            up = lying(T) and layer_of(T) > self.geom.layers
            top.append(flat(block, layer_of(T)) if up else block)
        slots = [flat(b, b.slot.layer) if b.slot is not None else b for b in state.slots]
        return state.model_copy(update={"slots": slots, "top": top})

    def steady(self, seen: TowerState) -> TowerState:
        """본 블록의 자리를 믿던 자리로 되돌린다. 정말 옮겨졌다고 할 만큼 벗어난 것만 읽은 자리로 둔다. 읽은 자리를 그대로 믿으면 층마다 자리가
        2 ~ 4 mm씩 달라지고, 가까이서 잰 벗어남이 그만큼 틀린다 (12-23 리허설 w4·w9: 놓기 앞에서 4.7, 6.1 mm). 탑 전체의 자리는 본 블록을
        다 모아 풀고 (`locate_tower`), 밀며 끌려간 층은 밀 때 가까이서 잰다."""
        before = {b.slot.key(): b.pose.to_matrix() for b in self.state.slots if b.slot is not None}
        was = {k: b for b in seen.slots if b.slot is not None for k in (b.slot.key(),)}

        def believed(k: tuple[int, int]) -> F:
            """믿던 자리. 없던 블록이면 그 층의 다른 블록들만큼 끌려간 제자리다."""
            if k in before:
                return before[k]
            T = self.geom.T_cell_slot(*k)
            beside = [before[j][:3, 3] - self.geom.slot_center(*j) for j in before if j[0] == k[0]]
            T[:2, 3] += np.median(beside, axis=0)[:2] if beside else 0.0
            return T

        home = {k: believed(k) for k in was}
        off = {k: (b.pose.to_matrix() - home[k])[:2, 3] / MM for k, b in was.items()}
        if len(off) >= ENOUGH_READ:
            same = np.median(list(off.values()), axis=0)
            off = {k: v - same for k, v in off.items()}
        moved = {k for k, v in off.items() if float(np.linalg.norm(v)) > READ_MM}
        for layer in {k[0] for k in off}:
            beside = {k: v for k, v in off.items() if k[0] == layer and k not in moved}
            together = np.median(list(beside.values()), axis=0) if len(beside) > 1 else np.zeros(2)
            if float(np.linalg.norm(together)) > LAYER_READ_MM:
                moved |= beside.keys()

        def kept(k: tuple[int, int], block: Block) -> Block:
            out = float((home[k][:3, 3] - self.geom.slot_center(*k)) @ self.geom.axis(k[0])) / MM
            pose = Pose.from_matrix(home[k])
            return block.model_copy(update={"pose": pose, "protrusion_mm": out})

        slots = [b if k in moved else kept(k, b) for k, b in was.items()]
        return seen.model_copy(update={"slots": slots})

    def accept(
        self,
        state: TowerState,
        drop: frozenset[tuple[int, int]] = frozenset(),
        complete: bool | None = None,
    ) -> Steps[None]:
        yield from super().accept(self.steady(state), drop, complete)
        self.push_by_tool()
        self.state = self.without_ghosts(self.leveled(self.state))
        yield from ask(game_scene(self.state, self.p), Done)

    def push_by_tool(self) -> None:
        """미는 것은 손가락이 아니라 도구다: 손가락으로 미는 자세가 이 탑 자리에 없어도, 물어 빼는 자세가 있으면 밀 수 있는 쪽으로 둔다
        (도구로 설 수 있는지는 `ToolArm.stands`가 그 자리에서 로봇에 묻는다)."""
        ways = frozenset((layer, index, sign) for layer, index, sign, _ in self.reach.grab)
        if not ways <= self.reach.push:
            self.reach = replace(self.reach, push=self.reach.push | ways)

    def without_ghosts(self, state: TowerState) -> TowerState:
        """다른 블록 속에 든 "떨어진 블록"과 "위에 놓인 블록"을 뺀다: 그대로 두면 장면에서 빼는 길과 미는 길을 막고, 위에 놓은 수를 더
        센다."""

        def sureness(block: Block) -> float:
            return 1.0 if block.confidence is None else block.confidence

        def real(blocks: list[Block], among: list[Block], limit: float) -> list[Block]:
            kept: list[Block] = []
            for block in sorted(blocks, key=sureness, reverse=True):
                share = buried(self.p, [*among, *kept], block)
                if share <= limit:
                    kept.append(block)
                    continue
                where = [round(v, 1) for v in block.pose.xyz_mm]
                self.say(f"헛것을 버린다: {where} mm의 블록은 몸의 {share:.0%}가 다른 블록 속이다")
            return [b for b in blocks if any(b is k for k in kept)]

        top = real(state.top, state.slots, TOP_BURIED)
        off = real(state.off_tower, [*state.slots, *top], BURIED)
        return state.model_copy(update={"top": top, "off_tower": off})

    def recheck(self) -> Steps[tuple[float, float] | None]:
        """탑이 믿는 자리에서 얼마나 옮겨졌는지 네 곳에서만 본다: (거리 [mm], 각 [°]). 믿는 탑은 고치지 않는다. 탑을 못 찾으면
        None이다. 탑이 돌아가 CHECK_VIEWS 가운데 빠진 자세가 있으면 남은 둘레 자세로 채운다."""
        best = sorted(self.reach.tour, key=lambda v: v.rsplit("/", 1)[-1] not in CHECK_VIEWS)
        blocks: list[Block] = []
        for view in sorted(best[: len(CHECK_VIEWS)]):
            try:
                seen = yield from look(view, "whole", margins=TOUR_MARGINS)
            except (Blocked, LookFailed) as error:
                self.report.look_errors.append(f"다시 보기 {view}: {error}")
                continue
            self.t_ms = max(self.t_ms, seen.t_ms)
            blocks.extend(seen.blocks)
        found = locate_tower(self.p, blocks)
        if found is None:
            return None
        d, turn = moved_by(self.p.tower, found.place)
        return d / MM, math.degrees(turn)

    # ---- 물기 ----

    def look_again(self, key: tuple[int, int], sign: int) -> Steps[F | None]:
        """못 문 뒤 나온 끝을 가까운 보기 자세 LOOK_AGAIN_VIEWS곳에서 다시 본다. 사진에서는 자리와 도는 각만 고치고 높이는 세어 둔
        층에서 온다: 사진 한 장의 높이는 ±3 mm 틀려, 그 높이로 물면 손가락이 위나 아래 블록에 걸린다. 못 보면 None이다."""
        believed = self.believed(key)
        if believed is None:
            return None
        axis, across = self.geom.axis(key[0]), self.geom.across(key[0])
        end = believed[:3, 3] + axis * sign * self.p.block.length / 2

        def distance(view: str) -> float:
            tcp = self.tcps.get(view)
            return math.inf if tcp is None else float(np.linalg.norm(tcp.to_matrix()[:3, 3] - end))

        margins = TOUR_MARGINS if self.tower_scene else None
        found: list[tuple[float, float, float]] = []
        for view in sorted(self.reach.tour, key=distance)[:LOOK_AGAIN_VIEWS]:
            where = f"{key[0]}층 {key[1]:+d} {view}"
            try:
                seen = yield from look(view, "whole", margins=margins)
            except (Blocked, LookFailed) as error:
                self.report.looks_again.append(f"{where}: {error}")
                continue
            self.t_ms = max(self.t_ms, seen.t_ms)
            near: list[tuple[float, float, float]] = []
            for T in (b.pose.to_matrix() for b in seen.blocks):
                d = (T[:3, 3] - believed[:3, 3]) / MM
                along, side = float(d @ axis), float(d @ across)
                turn = math.remainder(
                    math.atan2(T[1, 0], T[0, 0]) - math.atan2(believed[1, 0], believed[0, 0]),
                    math.pi,
                )
                if (
                    lying(T)
                    and layer_of(T) == key[0]
                    and abs(along) <= OUT_ALONG_MM
                    and abs(side) <= OUT_ACROSS_MM
                    and abs(math.degrees(turn)) <= AGAIN_TURN_DEG
                ):
                    near.append((along, side, turn))
            if not near:
                self.report.looks_again.append(f"{where}: 안 보임")
                continue
            found.append(min(near, key=lambda n: abs(n[0]) + abs(n[1])))
            self.report.looks_again.append(
                f"{where}: 길이 {found[-1][0]:+.1f}, 가로 {found[-1][1]:+.1f} mm"
            )
        if not found:
            return None
        along, side, turn = (float(v) for v in np.median(np.array(found), axis=0))
        c, s = math.cos(turn), math.sin(turn)
        T = believed.copy()
        T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
        T[:3, 3] += (axis * along + across * side) * MM
        slots = []
        for b in self.state.slots:
            if b.slot is not None and b.slot.key() == key:
                out = (b.protrusion_mm or 0.0) + along
                b = b.model_copy(update={"pose": Pose.from_matrix(T), "protrusion_mm": out})
            slots.append(b)
        self.state = self.state.model_copy(update={"slots": slots})
        yield from ask(game_scene(self.state, self.p), Done)
        return T

    def out_mm(self, layer: int, index: int, sign: int) -> float:
        """믿는 블록이 제자리에서 sign 쪽으로 나온 길이."""
        T = self.believed((layer, index))
        if T is None:
            return 0.0
        d = T[:3, 3] - self.geom.slot_center(layer, index)
        return float(d @ self.geom.axis(layer)) * sign / MM

    def step_back(self, mm: float, held: bool = False) -> Steps[None]:
        """선 자리에서 도구 축 뒤로 곧게 물러난다. 손가락 둘레의 블록이나 쥔 것이 닿아 있어도 나올 수 있게 탑에 닿는 것을 허락한다. held:
        장면에서 손에 붙인 것(도구나 블록)이 있다."""
        state = yield from ask(ReadState(), RobotState)
        if state.tcp is None:
            return
        T = state.tcp.to_matrix()
        back = Pose.from_matrix(moved(T, -T[:3, 2] * mm * MM))
        touching = [Contact(part="fingers", other=TOWER)]
        if held:
            touching.append(Contact(part="held", other=TOWER))
        yield from ask(Line(to=back, speed_mm_s=20.0, allowed=touching, exit_to=back), Moved)

    def lift_off(self) -> Steps[None]:
        """쥔 블록을 선 자리에서 곧게 위로 든다: 블록이 탑에 닿아 있으면 거기서는 어떤 길도 시작하지 못한다 (12-22 리허설: 닿은 뒤 한
        번 막히자 블록을 쥔 채 섰다). 막히면 덜 들어 본다. 쥔 것이 없으면 아무것도 하지 않는다."""
        for up in (self.p.top.lift, self.p.top.lift / 2):
            state = yield from ask(ReadState(), RobotState)
            if not state.holding or state.tcp is None:
                return
            to = Pose.from_matrix(moved(state.tcp.to_matrix(), Z * up))
            touching = [Contact(part="held", other=TOWER)]
            margins = [Margin(other=TOWER, mm=0.5)]
            try:
                yield from ask(
                    Line(to=to, speed_mm_s=20.0, allowed=touching, margins=margins, exit_to=to),
                    Moved,
                )
                return
            except Blocked as error:
                self.say(f"드는 길이 막힘 ({up / MM:.0f} mm): {error}")

    def pull_clear(self) -> Steps[None]:
        """막 뺀 블록이 같은 층 바로 옆의 나와 있는 블록에 붙어 있으면, 뺀 쪽으로 곧게 더 물러나 그 블록의 끝을 지난다. 믿는 자리로는 둘이
        겹쳐 있기 쉬워 거기서는 어떤 길도 시작하지 못한다 (12-25 리허설 dk6a: 9층 가운데가 40 mm 나온 채 옆 블록을 빼자 놓을 길이
        다 막혀 판이 블록을 쥔 채 끝났다). 뺀 줄을 이미 떠난 블록(놓다가 막혀 다시 놓는 때)은 건드리지 않는다."""
        key = self.move.extracted
        if key is None or self.held is None:
            return
        state = yield from ask(ReadState(), RobotState)
        if not state.holding or state.tcp is None:
            return
        tcp = state.tcp.to_matrix()
        block = tcp @ np.linalg.inv(self.held)
        b = self.p.block
        axis = self.geom.axis(key[0])
        off = block[:3, 3] - self.geom.slot_center(*key)
        if (
            abs(float(off @ Z)) > b.thickness / 2
            or abs(float(off @ np.cross(Z, axis))) > b.width / 2
        ):
            return
        out = axis * math.copysign(1.0, float(off @ axis))
        inner = float(block[:3, 3] @ out) - b.length / 2
        ends = [
            float(other.pose.to_matrix()[:3, 3] @ out) + b.length / 2
            for other in self.state.slots
            if other.slot is not None
            and other.slot.layer == key[0]
            and abs(other.slot.index - key[1])
            == 1  # 바로 옆 자리만: 한 자리 건너는 25 mm 떨어져 있다
        ]
        more = max(ends, default=inner) + BESIDE_CLEAR_MM * MM - inner
        if more <= 0:
            return
        to = Pose.from_matrix(moved(tcp, out * more))
        touching = [Contact(part="held", other=TOWER)]
        margins = [Margin(other=TOWER, mm=0.5)]
        try:
            yield from ask(
                Line(to=to, speed_mm_s=20.0, allowed=touching, margins=margins, exit_to=to), Moved
            )
            self.say(
                f"같은 층에 나와 있는 블록을 지나도록 뺀 쪽으로 {more / MM:.0f} mm 더 물러났다"
            )
        except Blocked as error:
            self.say(f"나와 있는 블록 옆에서 더 물러나는 길이 막힘 ({more / MM:.0f} mm): {error}")

    def take_up(self) -> Steps[None]:
        """앞 판이 본 탑으로 이어 간다 (`resume`): 둘러보지 않고 장면에 넣는다."""
        yield from ask(game_scene(self.state, self.p), Done)
        self.tower_scene = True

    # ---- 나와 있는 블록 (`QuickGame`이 깊이로 채운다) ----

    hunting = False

    def ready_blocks(self) -> list[tuple[int, int, int]]:
        return []

    def secure(self, layer: int, index: int, sign: int, pushed: bool = True) -> bool:
        return True

    def let_go(self, name: str, attached: bool = True) -> Steps[None]:
        """블록을 문 뒤 길이 막혔다: 그 자리에 풀어 놓고 들어온 길로 물러난다. 쥔 것이 없으면 아무것도 하지 않는다. attached: 문 블록을
        장면에서도 손에 붙였다."""
        state = yield from ask(ReadState(), RobotState)
        if not state.holding or state.tcp is None:
            return
        e = self.p.extract
        yield from ask(Grip(action="release", width_mm=e.open / MM), Gripped)
        if attached:
            yield from ask(Detach(name=name, group=TOWER), Done)
        T = state.tcp.to_matrix()
        back = Pose.from_matrix(moved(T, -T[:3, 2] * e.approach))
        fingers = [Contact(part="fingers", other=name)]
        yield from ask(Line(to=back, speed_mm_s=e.speed / MM, allowed=fingers, exit_to=back), Moved)

    # ---- 놓기 ----

    def spots_for(self, eta: int) -> list[TopSpot]:
        """도구 축 eta로 놓을 수 있는 자리: 낮은 층부터, 같은 층은 여유가 큰 것부터. 믿는 탑이나 값이 바뀌면 다시 셈한다."""
        key = (self.state, self.p, self.reach)
        if self._deep is None or any(a is not b for a, b in zip(self._deep[0], key, strict=True)):
            self._deep = (key, {})
        known = self._deep[1]
        if eta not in known:
            place = self.reach.place
            layers = NewLayer(self.p, self.state)
            found: list[TopSpot] = []
            for outside in (True, False):
                deep = overhang_mm(self.p, outside)

                def allowed(layer: int, index: int, sign: int, outside: bool = outside) -> bool:
                    there = (layer, index, sign, eta) in place
                    free = layer == self.geom.layers + 1 or (
                        self.tucks and self.flush(layers, layer - 1, index)
                    )
                    return there and from_outside(index, sign, eta, free) == outside

                found += top_spots(layers, self.p, self.state, overhang=deep * MM, allowed=allowed)
            known[eta] = sorted(found, key=lambda s: (s.layer, -round(s.margin / MM, 1)))
        return known[eta]

    def flush(self, layers: NewLayer, layer: int, side: int) -> bool:
        """새 층 layer의 끝들이 위층의 side 자리 바깥으로 나와 있지 않다: 거기서 들어가는 그리퍼 몸이 걸리지 않는다."""
        out = layers.axis(layer) * math.copysign(
            1.0, side * float(layers.axis(layer) @ layers.across(layer + 1))
        )
        ends = [
            float((T[:3, 3] - layers.center) @ out)
            for block in self.state.top
            if layer_of(T := block.pose.to_matrix()) == layer
        ]
        return max(ends, default=0.0) <= FLUSH_MM * MM

    def place_options(self, held: F | None, eta: int) -> Iterator[tuple[TopSpot, int]]:
        """든 블록을 놓을 (자리, 놓기 도구 축): 여유가 넉넉한 자리에서 낮은 층부터, 같은 층은 여유가 큰 것부터. 여유가 적은 자리는 그
        다음이고, 떨어질 자리는 내지 않는다 (SAFE_MM, LEAST_MM). 문 관계(held)를 알면 출발 자세에서 그 관계로 놓을 수 있는 것만이다
        (`_Game.place_options`와 같다)."""
        found = [
            (spot, e, room)
            for e in ((eta,) if held is None else (eta, -eta))
            for spot in self.spots_for(e)
            if (room := round(self.room(spot) / MM, 1)) >= LEAST_MM
        ]
        for spot, e, _ in sorted(found, key=lambda f: (f[2] < SAFE_MM, f[0].layer, -f[2])):
            tcp = self.tcps.get(place_start(spot.layer, spot.index, spot.sign, e))
            if held is None or tcp is None:
                yield spot, e
            elif place_tool(spot.T_block, held, tcp.to_matrix()) is not None:
                yield spot, e

    def room(self, spot: TopSpot) -> float:
        """그 자리에 놓았을 때의 여유 [m]."""
        return spot.margin

    def near_first(self, spot: TopSpot, sure: bool = False) -> Callable[[F, str], Steps[bool]]:
        """내려놓을 자리 위에 뜬 곳(hover)으로 가되, 탑 면이 보이는 곳에 먼저 서서 벗어난 양을 재고 간다. 못 재거나 반만 재면 다른 곳에서 한
        번 더 재어 합친다. 재러 설 길이 없거나 거기서 곧게 못 가면 거짓이다: 그때는 길을 찾아 간다. sure면 재러 설 길이 없는 자리에는 놓지
        않는다 (Blocked)."""

        def come(hover: F, start_name: str) -> Steps[bool]:
            d = facing(self.geom, hover[:3, 2])
            b = self.p.block
            half = np.array([b.length, b.width, b.thickness]) / 2
            top = [
                T
                for block in self.state.slots
                if layer_of(T := block.pose.to_matrix()) >= self.geom.layers - 1
            ]
            top += [block.pose.to_matrix() for block in self.state.top]
            back = float(spot.T_block[:3, 3] @ d) - half[1] - reach_back(top, half, d)
            above: F | None = None
            found: Found | None = None
            stuck: Blocked | None = None
            looks = 0
            out = spot.T_block[:3, 0]
            grip = out * math.copysign(1.0, float((hover[:3, 3] - spot.T_block[:3, 3]) @ out))
            loose = spot.layer - 1 > self.geom.layers
            under = Carrier(carrying(self, spot.layer - 1), grip, loose)
            seen = slots_of(self) | dict(under.blocks)
            for gap, down in PEEKS_MM:
                there = moved(hover, -d * (back + gap * MM) - Z * down * MM)
                there = behind(there, seen, half, d, middle_seen(self.geom))
                try:
                    to = ToPose(pose=Pose.from_matrix(there), near=start_name)
                    yield from ask(PathTo(to=to), Moved)
                except Blocked as error:
                    stuck = error
                    continue
                above, looks = moved(there, Z * down * MM), looks + 1
                found = self.aim(d, under, found) or found
                if looks == AIMS or (found is not None and found.whole):
                    break
            if above is None:
                if sure and stuck is not None:
                    raise Blocked(stuck.during, f"탑을 재러 설 곳이 없다 ({stuck})")
                return False
            stands = None
            if found is None or found.blank:
                stands = yield from self.standing()
            if stands is False:
                raise Fallen("놓을 탑이 안 보인다")
            self.aimed(d, under, found)
            if stands:
                return False  # 탑을 보러 간 자리다: 거기서 길을 찾아 간다
            # 곧장 가고, 먼저 놓은 블록에 가까우면 위로 올린 다음 간다: 그때 든 블록은 17 mm 위를 지나고, 가까운 것은 그리퍼뿐이다
            why = ""
            for path, mm in (
                ((hover,), CLEAR_MM),
                ((above, hover), self.p.top.tower_margin / MM),
            ):
                try:
                    for T in path:
                        clear = [Margin(other=TOWER, mm=mm)]
                        yield from ask(Line(to=Pose.from_matrix(T), margins=clear), Moved)
                    return True
                except Blocked as error:
                    why = str(error)
            self.say(f"재고 나서 놓을 자리 위로 곧게 못 간다: 길을 찾는다 ({why})")
            return False

        return come

    def standing(self) -> Steps[bool | None]:
        """놓을 탑이 가까이서 하나도 안 읽혔다: 물러나 보니 서 있나. None이면 보러 가지 않았다 (`QuickGame`이 깊이로 본다)."""
        yield from ()
        return None

    def place(self) -> Steps[bool]:
        """든 블록을 탑 위에 놓는다. 여유가 넉넉하고 탑을 재러 설 수 있는 자리부터 보고, 없으면 재지 않고 PLACE_TRIES곳을 해 본다. 다 막히면
        놓지 않는다: 여유가 LEAST_MM보다 적은 자리에 놓아 본 것은 떨어졌다."""
        assert self.hand is not None and self.held is not None
        yield from self.pull_clear()
        for sure in (SURE_TRIES, 0) if self.nearly else (0,):
            for spot, eta in islice(self.place_options(self.held, self.eta), sure or PLACE_TRIES):
                if sure and self.room(spot) < SAFE_MM * MM:
                    break  # 넉넉한 자리를 재지 않고라도 먼저 해 본다
                along, aside = place_in(self.geom, spot.T_block)
                where = (
                    f"{spot.layer}층 {spot.index:+d} (탑에서 길이로 {along:+.1f}, 옆으로"
                    f" {aside:+.1f} mm, 여유 {spot.margin / MM:.1f} mm)"
                )
                start = self.tcps[place_start(spot.layer, spot.index, spot.sign, eta)]
                name = self.hand

                def freed(spot: TopSpot = spot) -> None:
                    """손가락을 벌렸다: 그 뒤로 물러나다 막혀도 블록은 손이 아니라 탑 위에 있다."""
                    self.hand = self.held = None
                    self.move.placed = (spot.layer, spot.index, spot.sign)
                    top = [*self.state.top, Block(pose=Pose.from_matrix(spot.T_block))]
                    self.state = self.state.model_copy(update={"top": top})

                try:
                    come = self.near_first(spot, bool(sure)) if self.nearly else None
                    touch = yield from put_down(
                        self.p, spot, eta, name, self.held, start, self.see, come, freed
                    )
                except Blocked as error:
                    if self.hand is None or not (yield from self.still_holding()):
                        raise  # 놓은 뒤 물러나다 막혔다: 물러난 다음 이어 간다 (`Play.back_off`)
                    self.report.blocked.append(f"놓기 {where}: {error}")
                    self.say(self.report.blocked[-1])
                    if isinstance(error.during, Line | GuardedLine):
                        yield from self.lift_off()
                    continue
                felt = "못 느낌" if touch is None else f"셈한 높이에서 {touch:+.1f} mm"
                self.say(f"놓기 {where}: 닿음 {felt}")
                if self.tucks:
                    yield from self.tuck(name, touch)
                return (yield from self.end_turn())
        self.lose("robot", "no_place")
        return True

    def tuck(self, name: str, touch: float | None) -> Steps[None]:
        """방금 놓은 블록의 나온 끝을 밀어 넣고, 믿는 탑과 장면을 거기에 맞춘다. 장면을 옛 자리로 두면 손가락이 블록 속에 있다고 본다."""
        block = self.state.top[-1]
        center = NewLayer(self.p, self.state).center
        T = yield from tuck_in(self.p, center, block.pose.to_matrix(), name, self.say, touch or 0.0)
        if T is None:
            return
        laid = block.model_copy(update={"pose": Pose.from_matrix(T)})
        self.state = self.state.model_copy(update={"top": [*self.state.top[:-1], laid]})
        yield from ask(game_scene(self.state, self.p), Done)
        along, aside = place_in(self.geom, T)
        self.say(f"밀어 넣었다: 탑에서 길이로 {along:+.1f}, 옆으로 {aside:+.1f} mm")


def touch_down(T_place: F, exit_to: Pose | None) -> Steps[float | None]:
    """쥔 블록이 탑에 닿을 때까지 천천히 내려간다: 닿은 높이 (T_place에서 위로 [mm]). 끝까지 가도 닿지 않으면 None이다.

    셈한 높이에서 먼 곳에 지킴이가 한 번 선 것은 헛걸림일 수 있다: BACK_MM 올라갔다 다시 내려와, 같은 높이에서 또 서야 닿은 것이다."""
    touching = [Contact(part="held", other=TOWER)]

    def at(up_mm: float) -> Pose:
        return Pose.from_matrix(moved(T_place, Z * up_mm * MM))

    first: float | None = None
    for _ in range(TOUCHES):
        down = yield from ask(
            GuardedLine(
                to=at(-LOW_MM),
                speed_mm_s=SLOW_MM_S,
                load_change_percent=TOUCH_PERCENT,
                allowed=touching,
                margins=[Margin(other=TOWER, mm=0.5)],
                exit_to=exit_to,
            ),
            Guarded,
        )
        if not down.tripped:
            return None
        rise = down.tcp.xyz_mm[2] - float(T_place[2, 3]) / MM
        if abs(rise) <= TRUST_MM or (first is not None and abs(rise - first) <= SAME_MM):
            return rise
        first = rise
        yield from ask(
            Line(
                to=at(rise + BACK_MM),
                speed_mm_s=FAST_MM_S,
                allowed=touching,
                margins=[Margin(other=TOWER, mm=0.5)],
                exit_to=exit_to,
            ),
            Moved,
        )
    return None


def way_back(params: JengaParams, down: Pose, name: str) -> Steps[Pose]:
    """탑 위 자리 앞에 띄워 서서, 내려놓고(down) 손가락을 벌린 뒤 도구 축 뒤로 물러날 수 있는지 움직이지 않고 묻는다: 물러난 자세를 낸다.
    길이 없으면 Blocked다. 놓은 뒤에 알면 손가락이 블록을 둘러싼 채 갇힌다."""
    touching = [Contact(part="held", other=TOWER)]
    tower = [Margin(other=TOWER, mm=params.top.tower_margin / MM)]
    T = down.to_matrix()
    why = ""
    for retreat in (params.top.retreat, RETREAT_CLEAR):
        back = Pose.from_matrix(moved(T, -T[:3, 2] * retreat))
        q = Chain(
            steps=[
                Line(to=down, allowed=touching, margins=tower),
                Grip(action="release", width_mm=params.extract.open / MM),
                Detach(name=name, group=TOWER),
                Line(to=back, allowed=[Contact(part="fingers", other=name)], margins=tower),
            ]
        )
        checked = yield from ask(q, Checked)
        if checked.passed:
            return back
        last = checked.steps[-1]
        why = f"{retreat / MM:.0f} mm 물러나는 길의 {len(checked.steps)}번째 걸음: {last.why}"
    raise Blocked(q, f"놓은 뒤 물러날 길이 없다 ({why})")


def hover_over(params: JengaParams, T_place: F) -> Pose:
    """내려놓을 자리(T_place)의 바로 위에 먼저 서는 곳. 표의 출발 자세 위에 서면 그리퍼가 설계한 나옴(35 mm, 14 mm를 묾)만큼 탑에
    다가가, 실제로 놓을 때보다 2.5 mm 가깝다: 위에 둘을 놓으면 셋째부터 그 차이로 막혔다 (12-23 리허설)."""
    return Pose.from_matrix(moved(T_place, Z * (params.top.lift + HOVER)))


def put_down(
    params: JengaParams,
    spot: TopSpot,
    eta: int,
    name: str,
    held: F,
    start_tcp: Pose,
    see: Callable[[str], None],
    come: Callable[[F, str], Steps[bool]] | None = None,
    freed: Callable[[], None] = lambda: None,
) -> Steps[float | None]:
    """문 블록(장면에 붙인 name, 도구와의 관계 held)을 탑 위 spot에 놓고 물러난다 (`jenga_skills.place_top`과 같은 길, 내려가기만
    다르다). 닿은 높이(셈한 높이에서 위로 [mm])를 낸다. 닿음을 못 느꼈으면 셈한 높이 가까이에서 놓고 None이다. come: 내려놓을 자리 위에
    뜬 곳으로 가는 다른 길 (`ToolGame.near_first`). 거짓이면 길을 찾아 간다. freed: 손가락을 벌린 바로 뒤에 부른다."""
    touching = [Contact(part="held", other=TOWER)]
    tower = [Margin(other=TOWER, mm=params.top.tower_margin / MM)]
    start_name = place_start(spot.layer, spot.index, spot.sign, eta)
    go = PathTo(to=Named(name=start_name))
    T_place = place_tool(spot.T_block, held, start_tcp.to_matrix())
    if T_place is None:
        raise Blocked(go, "놓기 출발 자세의 손가락 쪽이 든 블록과 반대다 (도구 축 둘레 반 바퀴)")
    hover = hover_over(params, T_place)
    if come is None or not (yield from come(hover.to_matrix(), start_name)):
        try:
            yield from ask(PathTo(to=ToPose(pose=hover, near=start_name)), Moved)
        except Blocked:
            yield from ask(go, Moved)

    def at(up_mm: float) -> Pose:
        return Pose.from_matrix(moved(T_place, Z * up_mm * MM))

    above = at(params.top.lift / MM)
    yield from ask(Line(to=above, allowed=touching, margins=tower, exit_to=above), Moved)
    yield from way_back(params, at(NO_TOUCH_MM), name)
    see("놓기-위")
    fall = GuardedLine(
        to=at(NEAR_MM),
        speed_mm_s=FAST_MM_S,
        load_change_percent=PULL_GUARD_PERCENT,
        allowed=touching,
        margins=tower,
        exit_to=above,
    )
    if (yield from ask(fall, Guarded)).tripped:
        # 옆 블록에 걸쳤다: 그대로 누르면 둘 다 밀려난다
        raise Blocked(fall, f"셈한 높이보다 {NEAR_MM:.0f} mm 넘게 위에서 걸렸다")
    touch = yield from touch_down(T_place, above)
    let_go = at(NO_TOUCH_MM if touch is None else touch + RELIEF_MM)
    yield from ask(
        Line(to=let_go, speed_mm_s=SLOW_MM_S, allowed=touching, margins=tower, exit_to=above),
        Moved,
    )
    yield from ask(Grip(action="release", width_mm=params.extract.open / MM), Gripped)
    freed()
    yield from ask(Detach(name=name, group=TOWER), Done)
    T_down = let_go.to_matrix()
    fingers = [Contact(part="fingers", other=name)]
    for retreat in (params.top.retreat, RETREAT_CLEAR):
        back = Pose.from_matrix(moved(T_down, -T_down[:3, 2] * retreat))
        try:
            yield from ask(Line(to=back, allowed=fingers, margins=tower, exit_to=back), Moved)
            break
        except Blocked:
            if retreat == RETREAT_CLEAR:
                raise
    return touch
