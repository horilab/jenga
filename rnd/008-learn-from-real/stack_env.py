"""손에 든 블록 하나를 탑에 놓는 시도를 물리에서 걸음마다 고르며 돈다 (갈래 008): 자리 고르기 → 보고 고치며 내리기 → 놓기 → 밀어 맞추기.

시작은 둘이다.

    out, cut   13층 탑에서 블록 몇 개가 빠진 뒤의 탑 맨 위에 놓는다 (실물 목표 시험이 쓰는 것). 손은 블록의 나온 끝을 옆에서 물고 있다.
               out은 빼기 환경(`extract.py`)이 끝까지 돌고 남긴 탑과 손 안의 블록 자세 그대로이고, cut은 새로 쌓은 탑에서 몇 개를 미리 뺀 것이다
    scatter    책상에 흩어진 블록을 위에서 홈으로 집어 바닥부터 층층이 쌓는다

팔의 틀림은 `extract.Arm`이 쓰는 실물 기록을 걸음마다 쌓아 쓰고, 보는 틀림은 `senses.Noise`의 값이다. 처음 선 자리의 틀림은 갈래 007이
실물 장에서 잰 크기다 (`HOVER_*`). 블록이 어디에 어떻게 앉는지는 정하지 않는다: 물리가 낸다.

정책이 보는 것(`READ`)은 카메라로 볼 수 있는 것뿐이다. 닿았는지는 읽지 않는다: 내려보냈는데 틈이 줄지 않는 것으로만 안다.

    python stack_env.py starts <빼기 판 폴더>... --out <파일.npz>     # 빼낸 뒤의 탑과 손 안의 블록을 뽑아 둔다
    python stack_env.py run --kind out --starts <파일> --seeds 100 --jobs 2 --out <폴더>
    python stack_env.py show <폴더>
"""

import argparse
import ctypes
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import extract as ex
import mujoco
import numpy as np
import relive as rl
import senses as sn
import tower_world as tw
from numpy.typing import NDArray
from tower_world import F, Slot

MM = 1e-3
UP = np.array([0.0, 0.0, 1.0])
LAYERS = 20
ORDER: list[Slot] = [(layer, i) for layer in range(1, LAYERS + 1) for i in (-1, 0, 1)]
"""자세를 적는 차례. 앞의 39칸은 `extract.ORDER`와 같고, 그 뒤는 탑 위에 새로 놓은 블록이다"""

CHOOSING, HOVERING, AFTER = 0, 1, 2
SPOTS = 6
"""자리 고르기 여섯: 탑이 기운 쪽 끝을 잡고 놓기 셋(손 쪽, 가운데, 먼 쪽), 그 반대쪽 끝으로 셋"""
DOWN1, DOWN4, UP2, OUT, IN, FAR, NEAR, LEFT, RIGHT = range(SPOTS, SPOTS + 9)
RELEASE, KEEP, TUCK2, TUCK6, PRESS, DONE = range(SPOTS + 9, SPOTS + 15)
ACTIONS = (
    "손쪽",
    "가운데",
    "먼쪽",
    "뒤손쪽",
    "뒤가운데",
    "뒤먼쪽",
    "1 mm 내리기",
    "4 mm 내리기",
    "2 mm 올리기",
    "바깥으로",
    "안으로",
    "먼 쪽으로",
    "손 쪽으로",
    "왼쪽 비틀기",
    "오른쪽 비틀기",
    "놓기",
    "그만두기",
    "2 mm 밀어 넣기",
    "6 mm 밀어 넣기",
    "옆에서 밀기",
    "끝",
)
TURN_DEG, NUDGE_MM = 1.0, 1.0

LIFT_MM = 20.0
"""내려놓을 자리 위에 먼저 서는 높이 (params/jenga.toml [top] lift_mm)"""
SLOW, FAST = 0.003, 0.010
"""1 mm 내리기와 4 mm 내리기의 빠르기 [m/s] (갈래 007 `touch_down`과 실물 3 mm/s, `FAST_MM_S`)"""
OPEN_MM, BACK_MM = 30.0, 50.0
"""놓을 때 벌리는 폭과 도구 축 뒤로 물러나는 거리 (params [extract] open_mm, [top] retreat_mm)"""
BITE_MM, PAST_MM, TOWARD_DEG = ex.BITE_MM, ex.PAST_MM, ex.TOWARD_DEG
OUTSIDE_MM = (37.5 + 9.0 + 6.5) / 2
INSIDE_MM = (37.5 + 9.0 + 12.0) / 2
"""문 끝이 탑 밖으로 나오게 놓는 길이 (갈래 007 `overhang_mm`): 손이 탑 바깥에서 들어갈 때와 탑 위를 지나 들어갈 때"""
HOUSING = (0.0443, 0.0183, 0.0275)
HOUSING_BACK = 0.035
"""그리퍼 랙 집: 반 크기 (벌어지는 쪽, 당기는 쪽, 도구 축)와 도구 끝점에서 그 앞면까지 (horibot parts/gripper.py HOUSE_HL, HOUSE_HW,
H_TCP - H_BOTTOM). 카메라 몸은 넣지 않았다 (확인 필요)"""
WRIST = 0.1
"""`tower_world.Hand`의 도는 관절이 도구 끝점에서 뒤로 물러난 거리 [m]"""
HOVER_MM, HOVER_UP_MM, HOVER_DEG = 2.5, 0.8, 2.0
"""처음 선 자리가 겨눈 자리에서 벗어난 양의 표준편차: 옆·앞뒤와 위아래는 갈래 007 `arm_error.BY_AXIS_MM`(12-13 실물 장 90여 장),
도는 각은 12-08 실물 쌓기의 첫 블록이 3.1° 돌아 놓인 것 하나에서 어림했다 (확인 필요)"""
SEEN_DEG, SEEN_DEG_BIAS, SEEN_UP_MM = 0.7, 0.3, 0.6
"""도는 각의 읽기 (갈래 007 `arm_error.SEEN_DEG`, `TILT_DEG`)와, 높이 셈의 치우침 (12-08 실물에서 셈한 높이와 닿은 높이가
0.2 ~ 0.6 mm 달랐다, 12-13 실물은 1.3 mm 안)"""
KEEP_LAYERS = 5
"""놓는 층 아래로 이만큼의 층만 움직이고 그 밑은 굳힌다 (셈을 줄이려는 것. `--deep`이면 다 움직인다)"""
MOST_DECISIONS = 60
PRESS_MM = 3.0
"""멈춘 것이 보인 뒤로 더 눌러도 되는 양 [mm]. 팔의 실물 기록에서 걸음이 덜 가는 양(3 mm 안)보다 작지 않게 잡은 가정이다 (확인 필요)"""
GONE_MM = 60.0
"""든 블록이 손끝에서 이보다 멀어지면 손에서 빠진 것이다 (문 자리에서 가운데까지 28 mm)"""
GROOVE_BELOW_MM = 4.5
"""홈으로 집을 때 도구 끝점이 블록 윗면에서 내려간 깊이 (params [grip] tcp_below_top_mm)"""
GROOVE_IN_MM = 7.4
"""홈 속에서 벌리려고 보내는 안쪽 폭 [mm]: 손끝 두께 5.4 둘을 더하면 18.2로 홈(18)보다 0.2 넓다. 손가락 하나에 1 N쯤이다. 실물은 홈
밑의 45° 턱에 걸려 더 단단하다 (이 물리의 홈에는 턱이 없다, 확인 필요)"""
SIDE_GAP_MM = 1.0
"""처음 쌓기에서 양옆 자리를 바깥으로 더 띄우는 틈 (params [stack] gap_mm)"""

COLS = (
    "phase",
    "action",
    "mask",
    "groove",
    "spot_v",
    "end",
    "layer",
    "occ_near",
    "occ_mid",
    "occ_far",
    "lean_out",
    "lean_v",
    "sent_down",
    "sent_out",
    "sent_v",
    "sent_turn",
    "off_out",
    "off_v",
    "off_yaw",
    "gap",
    "pitch",
    "roll",
    "near",
    "far",
    "top_moved",
    "moved",
    "down",
    "stick",
    "tucked",
    "width",
    "hand_up",
    "speed",
)
"""걸음마다 적는 참값. 방향은 놓는 틀이다: out은 블록의 문 끝 쪽(탑 바깥), v는 손에서 먼 쪽. off_*는 든 블록이 놓을 자리에서 벗어난 양
[mm, °], gap은 블록 밑과 받칠 층 윗면의 틈, pitch는 문 끝이 들린 각, near·far는 같은 층의 손 쪽·먼 쪽 이웃과의 틈(없으면 30),
top_moved는 받칠 층, moved는 다른 블록 가운데 가장 많이 움직인 거리, stick은 나온 끝이 탑 면에서 나온 길이다"""

READ = (
    "phase",
    "groove",
    "spot_v",
    "end",
    "layer",
    "occ_near",
    "occ_mid",
    "occ_far",
    "lean_out",
    "lean_v",
    "sent_down",
    "off_out",
    "off_v",
    "off_yaw",
    "gap",
    "pitch",
    "near",
    "far",
    "top_moved",
    "stick",
    "tucked",
)
"""걸음마다 읽는 것. 보낸 양(sent_down, tucked) 말고는 다 카메라가 본 것이다"""


# ---- 자리 셈 (갈래 007 `NewLayer`) ----


def aside(laid: list[float], index: int, wide: float = 25.0, edge: float = 37.5) -> float:
    """그 자리의 블록 가운데가 탑 가운데에서 옆으로 간 거리 [mm]. laid는 같은 층에 이미 놓인 블록들의 옆 자리다."""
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
    away = max((wide + edge - 2 * beside) / 3, 0.0)
    return -away if high is not None else away


def along(T: F, way: F) -> F:
    """블록의 길이 축을 way 쪽으로 돌려 수평으로 눕힌 단위 벡터."""
    return ex.flat(T[:3, 0] * (1.0 if T[:3, 0] @ way >= 0.0 else -1.0))


def bottom(T: F, thick: float) -> float:
    """블록에서 가장 낮은 곳의 높이 [m]."""
    half = np.array([tw.LENGTH, tw.WIDTH, thick]) / 2
    return float(T[2, 3] - np.abs(T[2, :3]) @ half)


# ---- 손 안의 블록 ----


@dataclass(frozen=True)
class Grasp:
    """손 틀에서 본 든 블록의 자세 (블록의 x가 문 끝 쪽). side는 손이 다가간 쪽, groove면 위에서 홈으로 집은 것이다."""

    T: F
    side: float = 1.0
    groove: bool = False


def hand_frame(out: F, side: float, groove: bool, toward: float = TOWARD_DEG) -> F:
    """손의 방향: (손가락이 벌어지는 쪽, 당기는 쪽, 다가가는 쪽). 옆에서 물면 `extract.Attempt._grip`과 같다."""
    if groove:
        return np.column_stack([out, np.cross(-UP, out), -UP])
    approach = tw.rotz(np.radians(side * (90.0 + toward))) @ out
    return np.column_stack([UP, np.cross(approach, UP), approach])


def side_grasp(
    side: float,
    bite: float = BITE_MM,
    past: float = PAST_MM,
    toward: float = TOWARD_DEG,
    high: float = 0.0,
) -> Grasp:
    """블록의 나온 끝을 옆에서 문 관계. 기본값은 로봇이 그렇게 물었다고 믿는 것이다."""
    out = np.array([1.0, 0.0, 0.0])
    R = hand_frame(out, side, False, toward)
    at = (out * (tw.LENGTH / 2 / MM - bite) + R[:, 2] * past + UP * high) * MM
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, -R.T @ at
    return Grasp(T, side)


def groove_grasp(
    off_x: float = 0.0, off_y: float = 0.0, turn: float = 0.0, thick: float = tw.THICK
) -> Grasp:
    """홈으로 집은 관계: 손이 블록 가운데에서 (길이, 폭)으로 비끼고 turn° 돌아 있다."""
    R = hand_frame(tw.rotz(np.radians(turn)) @ np.array([1.0, 0.0, 0.0]), 1.0, True)
    at = np.array([off_x * MM, off_y * MM, thick / 2 - GROOVE_BELOW_MM * MM])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, -R.T @ at
    return Grasp(T, 1.0, True)


# ---- 시작 ----


@dataclass
class Start:
    """탑 하나와 거기에 놓을 블록들. pool은 블록의 이름(원래 자리)이고, 두께와 모양은 `Tower`의 표에 그 이름으로 남아 있다."""

    tower: tw.Tower
    pool: list[Slot]
    world: str
    seed: int
    grasps: dict[Slot, Grasp] = field(default_factory=dict)
    """손 안의 자세를 아는 블록 (빼기 환경이 남긴 것). 나머지는 무는 틀림을 새로 뽑는다"""
    table: dict[Slot, F] | None = None
    """책상에 놓인 블록들 (scatter)"""

    def copy(self) -> "Start":
        t = self.tower
        twin = tw.Tower(
            {s: T.copy() for s, T in t.poses.items()},
            dict(t.heights),
            t.friction,
            t.spring,
            dict(t.extra),
            dict(t.grip),
            dict(t.thick),
            dict(t.top),
            dict(t.ends),
        )
        table = None if self.table is None else {s: T.copy() for s, T in self.table.items()}
        return Start(twin, list(self.pool), self.world, self.seed, dict(self.grasps), table)


def _world(rng: np.random.Generator) -> str:
    names, shares = zip(*ex.WORLD_MIX, strict=True)
    return str(rng.choice(names, p=np.asarray(shares) / sum(shares)))


def cut_start(seed: int, pulled: int | None = None) -> Start:
    """새로 쌓은 탑에서 블록 몇 개(1 ~ 6)를 규칙에 맞게 미리 뺀 것."""
    rng = np.random.default_rng([seed, 21])
    world = _world(rng)
    t = tw.draw_real(np.random.default_rng(seed), rl.WORLDS[world][0])
    pool: list[Slot] = []
    for _ in range(int(rng.integers(1, 7)) if pulled is None else pulled):
        spots = ex.candidates(t, 0.1)
        if not spots:
            break
        s = spots[int(rng.integers(len(spots)))]
        t.poses.pop(s)
        pool.append(s)
    return Start(t, pool, world, seed)


def _mat(p: Any) -> F:
    T = np.eye(4)
    m = np.zeros(9)
    q = np.asarray(p[3:], dtype=np.float64)
    mujoco.mju_quat2Mat(m, q / np.linalg.norm(q))
    T[:3, :3], T[:3, 3] = m.reshape(3, 3), p[:3]
    return T


def out_start(book: dict[str, Any], i: int) -> Start:
    """빼기 환경이 블록을 빼낸 바로 뒤의 탑과 손 안의 블록 (`starts`가 뽑아 둔 것)."""
    m = book["meta"][i]
    t = tw.draw_real(np.random.default_rng(m["seed"]), rl.WORLDS[m["world"]][0])
    slot: Slot = (m["layer"], m["place"])
    pool = [slot]
    for s, p in zip(ex.ORDER, book["poses"][i], strict=True):
        if s == slot or not np.any(p):
            t.poses.pop(s)
            if s != slot:
                pool.append(s)
        else:
            t.poses[s] = _mat(p)
    H, B = _mat(book["hands"][i]), _mat(book["poses"][i][ex.ORDER.index(slot)])
    if B[:3, 0] @ np.asarray(m["u"]) < 0.0:
        B[:3, :2] *= -1.0  # 블록은 반 바퀴 돌려도 같은 모양이다: x를 문 끝 쪽으로 둔다
    return Start(
        t, pool, m["world"], m["seed"], {slot: Grasp(np.linalg.inv(H) @ B, m["hidden"]["side"])}
    )


BATCH = 6
"""집는 자리에 한 번에 놓는 블록 수. 다 집으면 새로 흩어 놓는다 (12-08 실물에서도 사람이 더 놓았다)"""
DESK_MM = 70.0
"""집는 자리에서 블록 가운데가 놓이는 반 폭 (params [pick]: 140 × 140 mm)"""


def _apart(a: F, b: F, slack: float = 0.0) -> bool:
    """눕힌 블록 둘이 위에서 보아 겹치지 않나 (나누는 축 찾기)."""
    half = np.array([tw.LENGTH, tw.WIDTH]) / 2
    d = (b[:2, 3] - a[:2, 3]).copy()
    for n in (a[:2, 0], a[:2, 1], b[:2, 0], b[:2, 1]):
        reach = np.abs(n @ a[:2, :2]) @ half + np.abs(n @ b[:2, :2]) @ half
        if abs(float(n @ d)) >= reach + slack:
            return True
    return False


def _lean(rng: np.random.Generator, s: Slot, out: dict[Slot, F], t: tw.Tower) -> bool:
    """블록 s를 놓인 블록 하나에 한 끝을 걸쳐 기대 놓는다. 자리가 없으면 거짓이다."""
    for _ in range(200):
        under = list(out)[int(rng.integers(len(out)))]
        A, high = out[under], t.thick[under]
        d = float(rng.uniform(0.050, 0.065))
        """책상에 닿은 끝에서 밑 블록의 모서리까지"""
        a = float(np.arctan2(high, d))
        way = A[:3, 1] * float(rng.choice((-1.0, 1.0)))  # 밑 블록의 옆에서 기댄다
        foot = A[:3, 3] - way * (tw.WIDTH / 2 + d) + A[:3, 0] * float(rng.uniform(-0.02, 0.02))
        x = way * np.cos(a) + UP * np.sin(a)
        T = np.eye(4)
        T[:3, 0], T[:3, 1] = x, np.cross(UP, way)
        T[:3, 2] = np.cross(T[:3, 0], T[:3, 1])
        T[:3, 3] = foot * (1.0, 1.0, 0.0) + x * tw.LENGTH / 2 + T[:3, 2] * (t.thick[s] / 2 + 5e-4)
        lying = tw.pose(T[0, 3], T[1, 3], 0.0, float(np.arctan2(way[1], way[0])))
        others = [other for k, other in out.items() if k != under]
        if max(abs(T[0, 3]), abs(T[1, 3])) <= DESK_MM * MM and all(
            _apart(lying, other, 1e-3) for other in others
        ):
            out[s] = T
            return True
    return False


def scatter(rng: np.random.Generator, slots: list[Slot], t: tw.Tower) -> dict[Slot, F]:
    """블록들을 책상에 흩는다: 자리와 방향이 제각각이고, 셋에 하나쯤은 앞의 블록에 옆을 맞대어 붙고, 넷에 하나쯤의 흩기에는 다른
    블록에 한 끝을 걸치고 기댄 것이 있다 (12-08 실물 판에 셋 다 있었다). 뒤집히거나 선 것은 넣지 않았다: 집을 솜씨가 없다."""
    out: dict[Slot, F] = {}
    leaning = slots[-1] if len(slots) > 1 and rng.random() < 0.25 else None
    for s in slots:
        if s == leaning and _lean(rng, s, out, t):
            continue
        for _ in range(2000):
            if out and rng.random() < 0.35:
                T = list(out.values())[int(rng.integers(len(out)))].copy()
                side = float(rng.choice((-1.0, 1.0)))
                T[:3, 3] += T[:3, 1] * side * (tw.WIDTH + 5e-5)
                T[:3, 3] += T[:3, 0] * float(rng.uniform(-0.02, 0.02))
            else:
                x, y = rng.uniform(-DESK_MM, DESK_MM, 2) * MM
                T = tw.pose(x, y, 0.0, float(rng.uniform(-np.pi, np.pi)))
            T[2, 3] = t.thick[s] / 2 + 2e-5
            if max(abs(T[0, 3]), abs(T[1, 3])) <= DESK_MM * MM and all(
                _apart(T, other, 1e-5) for other in out.values()
            ):
                out[s] = T
                break
    return out


def scatter_start(seed: int, layers: int = 4) -> Start:
    """책상에 흩어진 블록으로 layers층을 쌓는 판의 시작."""
    rng = np.random.default_rng([seed, 22])
    world = _world(rng)
    t = tw.draw_real(np.random.default_rng(seed), rl.WORLDS[world][0], layers)
    pool = list(t.poses)
    t.poses.clear()
    table = scatter(rng, pool[:BATCH], t)
    return Start(t, pool, world, seed, table=table)


# ---- 보는 틀림 ----

NOISE = sn.Noise()


class Looks:
    """시도 하나 동안의 읽기: 시도마다 한 번 뽑는 치우침과 걸음마다의 잡음 (`senses.Noise`의 값)을 참값에 섞는다."""

    def __init__(self, rng: np.random.Generator, noise: sn.Noise = NOISE) -> None:
        self.rng, self.noise = rng, noise
        self.bias = {
            "off_out": float(rng.normal(0.0, noise.block_bias)),
            "off_v": float(rng.normal(0.0, noise.block_bias)),
            "off_yaw": float(rng.normal(0.0, SEEN_DEG_BIAS)),
            "gap": float(rng.normal(0.0, SEEN_UP_MM)),
            "stick": float(rng.normal(0.0, noise.beside_bias)),
        }

    def read(self, rows: F) -> F:
        a = np.atleast_2d(np.asarray(rows, dtype=np.float64))
        n, rng, steps = self.noise, self.rng, len(a)
        out = a[:, [COLS.index(k) for k in READ]].copy()
        r = READ.index
        sigma = {
            "off_out": n.block,
            "off_v": n.block,
            "off_yaw": SEEN_DEG,
            "gap": n.side,
            "pitch": float(np.degrees(n.end_up / 60.0)),
            "near": n.side,
            "far": n.side,
            "lean_out": n.block,
            "lean_v": n.block,
            "top_moved": n.beside,
            "stick": n.side,
        }
        for key, s in sigma.items():
            out[:, r(key)] += self.bias.get(key, 0.0) + rng.normal(0.0, s, steps)
        lost = rng.random(steps) < n.block_lost
        for key in ("off_out", "off_v", "off_yaw", "gap", "near", "far"):
            out[lost, r(key)] = np.nan
        choosing = a[:, COLS.index("phase")] == CHOOSING
        for key in ("off_out", "off_v", "off_yaw", "gap", "pitch", "near", "far", "stick"):
            out[choosing, r(key)] = 0.0  # 아직 블록을 가져가지 않았다
        return out


SIZE = 41


def features(reads: F) -> NDArray[np.float32]:
    """지금까지 읽은 걸음들 (걸음, len(READ)) → 정책에 넣는 칸."""
    a = np.asarray(reads, dtype=np.float64)
    r = READ.index
    last = a[-1]
    now = a[a[:, r("phase")] == last[r("phase")]]
    hover = a[a[:, r("phase")] == HOVERING]

    def v(key: str) -> float:
        x = last[r(key)]
        return 0.0 if np.isnan(x) else float(x)

    def back(key: str, n: int = 3) -> float:
        """안 읽힌 것을 뺀 마지막 n걸음의 가운데 값."""
        c = now[:, r(key)]
        c = c[~np.isnan(c)][-n:]
        return float(np.median(c)) if len(c) else 0.0

    def closing(n: int) -> float:
        """마지막 n걸음에 내려보낸 양 가운데 틈이 줄지 않은 양 [mm]: 블록이 내려가다 멈추면 커진다."""
        part = hover[-(n + 1) :]
        part = part[~np.isnan(part[:, r("gap")])]
        if len(part) < 2:
            return 0.0
        sent = part[-1, r("sent_down")] - part[0, r("sent_down")]
        return float(sent + part[-1, r("gap")] - part[0, r("gap")])

    phase, spot = last[r("phase")], last[r("spot_v")]
    out = [
        *(1.0 if phase == k else 0.0 for k in (CHOOSING, HOVERING, AFTER)),
        last[r("groove")],
        *(1.0 if phase != CHOOSING and spot == k else 0.0 for k in (-1, 0, 1)),
        last[r("end")],
        (last[r("layer")] - 14.0) / 6.0,
        last[r("occ_near")],
        last[r("occ_mid")],
        last[r("occ_far")],
        v("lean_out") / 10.0,
        v("lean_v") / 10.0,
        last[r("sent_down")] / 20.0,
        len(hover) / 30.0,
        v("off_out") / 5.0,
        back("off_out") / 5.0,
        v("off_v") / 5.0,
        back("off_v") / 5.0,
        abs(back("off_v")) / 5.0,
        v("off_yaw") / 5.0,
        back("off_yaw") / 5.0,
        abs(back("off_yaw")) / 5.0,
        v("gap") / 10.0,
        back("gap", 2) / 10.0,
        closing(1),
        closing(2),
        closing(4),
        v("pitch"),
        back("pitch"),
        min(back("near"), 10.0) / 5.0,
        min(back("far"), 10.0) / 5.0,
        min(back("near"), back("far"), 5.0) / 2.0,
        v("top_moved"),
        back("top_moved"),
        v("stick") / 20.0,
        back("stick") / 20.0,
        last[r("tucked")] / 20.0,
        len(now) / 10.0,
        float(np.isnan(last[r("off_v")])),
    ]
    assert len(out) == SIZE, len(out)
    return np.asarray(out, dtype=np.float32)


# ---- 물리 ----


class HandWorld(tw.World):
    """그리퍼 랙 집까지 부딪히고, 손을 세로축 둘레로 비틀 수 있는 세계."""

    @staticmethod
    def _hand(hand: tw.Hand) -> tuple[list[str], list[str]]:
        lines, tail = tw.World._hand(hand)
        at = -(HOUSING_BACK + HOUSING[2])
        lines.insert(
            len(lines) - 1,
            f'        <geom name="housing" type="box" pos="0 0 {at:.6g}" size="{HOUSING[0]} {HOUSING[1]}'
            f' {HOUSING[2]}" contype="0" conaffinity="{tw.SKIN}" mass="0" friction="0.25 0.005 0.0001"'
            ' rgba="0.2 0.2 0.25 1"/>',
        )
        return lines, tail

    def turned(self, joint: str, rad: float) -> None:
        self.model.qpos_spring[self.model.jnt_qposadr[self.model.joint(joint).id]] = rad

    def go(self, to: F, speed: float, joint: str = "", a0: float = 0.0, a1: float = 0.0) -> None:
        """밑동을 to로 보내며 손을 a0에서 a1 [rad]까지 비튼다."""
        start = self.where.copy()
        reach = max(float(np.linalg.norm(to - start)), abs(a1 - a0) * WRIST)
        steps = max(1, round(reach / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self._set_base(start + (to - start) * k / steps)
            if joint:
                self.turned(joint, a0 + (a1 - a0) * k / steps)
            mujoco.mj_step(self.model, self.data)


# ---- 시도 하나 ----


class Placement:
    """든 블록 하나를 탑 t의 맨 위에 놓는 시도. `step`으로 손짓을 하나씩 한다."""

    def __init__(
        self,
        t: tw.Tower,
        block: Slot,
        grasp: Grasp,
        rng: np.random.Generator,
        world: str,
        traces: ex.Traces,
        deep: bool = False,
    ) -> None:
        self.t, self.block, self.grasp, self.world = t, block, grasp, world
        self.contact_s = rl.WORLDS[world][1]
        self.arm = ex.Arm(rng, traces)
        self.groove = grasp.groove
        top = max((s[0] for s in t.poses), default=0)
        full = sum(1 for s in t.poses if s[0] == top) == 3
        self.layer = top + 1 if full or (not self.groove and top < 14) else max(top, 1)
        self.frozen = [s for s in t.poses if s[0] < self.layer - KEEP_LAYERS] if not deep else []
        self.hidden: dict[str, float] = {
            "aim_out_mm": float(rng.normal(0.0, HOVER_MM)),
            "aim_v_mm": float(rng.normal(0.0, HOVER_MM)),
            "aim_up_mm": float(rng.normal(0.0, HOVER_UP_MM)),
            "aim_deg": float(rng.normal(0.0, HOVER_DEG)),
            "width_mm": float(rng.uniform(*ex.WIDTH_MM)),
            "palm": float(np.exp(rng.uniform(0.0, np.log(3.75)))),
            "face_mm": float(rng.normal(0.0, 1.0)),
        }
        self.looks = Looks(np.random.default_rng(int(rng.integers(2**62))))
        self.seen = np.random.default_rng(int(rng.integers(2**62)))
        """규칙이 손의 자리만 따로 잴 때 쓰는 난수 (`aim`)"""
        self._frame()
        self.blocked: dict[tuple[int, int], bool] = {}
        self.w: HandWorld | None = None
        self.phase, self.k, self.trace = CHOOSING, 0, 0
        self.end_, self.spot_v, self.index = 0, 0, 0
        self.sent = np.zeros(3)  # (바깥, 먼 쪽, 위)로 보낸 양 [mm]
        self.turn, self.turned = 0.0, 0.0  # 보낸 각과 간 각 [°]
        self.drift = np.zeros(3)  # 팔이 보낸 자리에서 벗어난 양 [mm, 세계]
        self.tucked, self.pusher = 0.0, ""
        self.start: dict[Slot, F] = dict(t.poses)
        self.speed = 0.0
        self.done, self.result, self.unstable = False, "", False
        self.end: dict[str, float] = {}
        self.rows: list[list[float]] = []
        self.reads: list[F] = []
        self.poses: list[NDArray[np.float32]] = []
        self.hands: list[NDArray[np.float32]] = []
        self._note(-1)

    @staticmethod
    def fresh(start: Start, rng: np.random.Generator, deep: bool = False) -> "Placement":
        """시작의 첫 블록을 든 시도. 탑은 베껴 쓴다."""
        s = start.copy()
        block = s.pool[0]
        traces = ex._TRACES[0] if ex._TRACES else ex.Traces.load()
        return Placement(
            s.tower, block, s.grasps.get(block) or drawn_grasp(rng), rng, s.world, traces, deep
        )

    # ---- 틀 ----

    def _frame(self) -> None:
        """놓는 틀: 탑의 맨 위에 다 찬 층의 가운데와 방향, 기운 양."""
        t, under = self.t, self.layer - 1
        base = [t.poses[s] for s in t.poses if s[0] == min(13, max(under, 1))]
        self.axis = np.array([1.0, 0.0, 0.0]) if self.layer % 2 else np.array([0.0, 1.0, 0.0])
        self.centre, lean = np.zeros(3), np.zeros(3)
        if under >= 1:
            low = [T for s, T in t.poses.items() if s[0] == 1]
            self.centre = np.mean([T[:3, 3] for T in base], axis=0) * (1.0, 1.0, 0.0)
            lean = self.centre - np.mean([T[:3, 3] for T in low], axis=0) * (1.0, 1.0, 0.0)
            n = min(13, under)
            a = np.array([1.0, 0.0, 0.0]) if n % 2 else np.array([0.0, 1.0, 0.0])
            way = ex.flat(np.sum([along(T, a) for T in base], axis=0))
            if (self.layer - n) % 2:
                way = np.cross(UP, way)
            self.axis = way * (1.0 if way @ self.axis >= 0.0 else -1.0)
        self.lean = lean / MM
        self.supports = [s for s in t.poses if s[0] == under]
        self.support = max(
            (float(t.poses[s][2, 3]) + t.thick.get(s, tw.THICK) / 2 for s in self.supports),
            default=0.0,
        )
        self.first = self.axis if self.lean @ self.axis >= 0.0 else -self.axis
        """탑이 기운 쪽의 끝: 자리 0 ~ 2는 이 끝이 손에 오게 놓는다"""

    def ways(self, end: int) -> tuple[F, F]:
        """그 끝으로 놓을 때의 (바깥, 손에서 먼 쪽)."""
        out = self.first if end == 0 else -self.first
        return out, self.grasp.side * np.cross(UP, out)

    def laid(self, v: F) -> list[float]:
        """놓는 층에 이미 놓인 블록들의 옆 자리 [mm, v 쪽이 +]."""
        return [
            float((T[:3, 3] - self.centre) @ v) / MM
            for s, T in self.t.poses.items()
            if s[0] == self.layer
        ]

    def taken(self, v: F) -> list[bool]:
        """(손 쪽, 가운데, 먼 쪽) 자리에 블록이 있나."""
        at = self.laid(v)
        named = [(self.layer, k * self._sign(v)) in self.t.poses for k in (-1, 0, 1)]
        there = [any(abs(u - k * 28.0) < 14.0 for u in at) for k in (-1, 0, 1)]
        both = [a or b for a, b in zip(named, there, strict=True)]
        return (
            named if all(both) else both
        )  # 이름이 남은 자리만 준다: 덮어쓰면 탑에서 블록이 사라진다

    def _sign(self, v: F) -> int:
        """손에서 먼 쪽(+1)의 자리 이름이 그 층에서 +1인가 -1인가."""
        across = np.array([0.0, 1.0, 0.0]) if self.layer % 2 else np.array([-1.0, 0.0, 0.0])
        return 1 if v @ across > 0 else -1

    def target(self, end: int, spot_v: int) -> F:
        """그 자리에 놓을 블록 가운데의 자리 [m] (높이는 밑면이 받칠 층에 닿을 때). 갈래 007의 자리 셈 그대로다."""
        out, v = self.ways(end)
        half = self.t.thick.get(self.block, tw.THICK) / 2
        if self.groove:
            # 가운데 블록이 놓여 있으면 거기서 잰다 (12-08 실물 쌓기 판의 고침 7)
            inner = next((u for u in self.laid(v) if abs(u) < 12.5), 0.0) if spot_v else 0.0
            mm_out, mm_v = 0.0, inner + spot_v * (tw.WIDTH / MM + SIDE_GAP_MM)
        else:
            mm_v = aside(self.laid(v), spot_v)
            mm_out = OUTSIDE_MM if spot_v < 0 else INSIDE_MM
            if self.layer > 14:
                # 아래 새 층의 옆 블록이 탑 옆면보다 더 나와 있으면 그만큼 더 나오게 놓는다 (`NewLayer.beyond`)
                edges = [
                    float((self.t.poses[s][:3, 3] - self.centre) @ out) / MM + 12.5 - 37.5
                    for s in self.supports
                ]
                mm_out += max(0.0, *edges)
        return self.centre + (out * mm_out + v * mm_v) * MM + UP * (self.support + half)

    # ---- 고를 수 있는 손짓 ----

    def mask(self) -> NDArray[np.bool_]:
        m = np.zeros(len(ACTIONS), dtype=np.bool_)
        if self.done:
            return m
        if self.phase == CHOOSING:
            for end in (0,) if self.groove else (0, 1):
                _, v = self.ways(end)
                m[end * 3 : end * 3 + 3] = [not x for x in self.taken(v)]
            clear = m.copy()
            for k in np.flatnonzero(m):
                clear[k] = not self.blocks(int(k) // 3, int(k) % 3 - 1)
            m = clear if clear.any() else m
        elif self.phase == HOVERING:
            m[DOWN1 : RELEASE + 2] = True
            m[UP2] = self.sent[2] <= -2.0
            # 멈춘 것이 보이는데 더 누르지 않는다: 실물에서는 보호 정지가 날 일이고, 배울 일이 아니라 위험할 때 멈춤이다
            m[[DOWN1, DOWN4]] = self.sent[2] > -(LIFT_MM + 6.0) and self.pressed() < PRESS_MM
        else:
            m[DONE] = True
            m[[TUCK2, TUCK6]] = self.tucked < 40.0
            m[PRESS] = self.groove and self.spot_v != 0 and self.tucked < 40.0
        return m

    def pressed(self) -> float:
        """처음 선 데서 내려보낸 양 가운데 틈이 줄지 않은 양 [mm], 읽은 것으로만 셈한다."""
        a = np.asarray(self.reads)
        a = a[a[:, READ.index("phase")] == HOVERING]
        a = a[~np.isnan(a[:, READ.index("gap")])]
        if len(a) < 2:
            return 0.0
        down, gap = a[:, READ.index("sent_down")], a[:, READ.index("gap")]
        return float(np.median(down[-2:] + gap[-2:]) - np.median(down[:2] + gap[:2]))

    def blocks(self, end: int, spot_v: int) -> bool:
        """틀림없이 섰다고 셈하면 그 자리의 손이 탑에 걸리나. 실물 프로그램도 움직이기 전에 부딪힘을 셈해 막힌 자리를 건너뛴다
        (갈래 007 `PlaceTop.place`): 배울 일이 아니라 누가 고르든 똑같이 받는 규칙이다."""
        if (end, spot_v) not in self.blocked:
            out, _ = self.ways(end)
            goal = self.target(end, spot_v)
            believed = groove_grasp() if self.groove else side_grasp(self.grasp.side)
            R = hand_frame(out, self.grasp.side, self.groove)
            at = goal - R @ believed.T[:3, 3] + UP * MM
            t = self.t
            near = {s: T for s, T in t.poses.items() if s[0] >= self.layer - 2}
            w = HandWorld(
                tw.Tower(near, {}, t.friction, t.spring, t.extra, {}, t.thick, t.top, t.ends),
                hand=tw.Hand(R=R, at=at, opening=0.0 if self.groove else OPEN_MM * MM),
            )
            self.blocked[end, spot_v] = bool(near) and bool(w.hand_hits(1e-3))
        return self.blocked[end, spot_v]

    def truth(self, col: str) -> float:
        return self.rows[-1][COLS.index(col)]

    def aim(self) -> tuple[float, float, float]:
        """손만 잰 어긋남 (바깥, 먼 쪽 [mm], 각 [°]): 갈래 007이 놓기 앞에서 재는 것은 탑과 팔의 어긋남이고, 손 안에서 블록이 비낀
        양은 모른다. 잰 값의 틀림은 그 재기의 리허설(48번에 옆 0.9, 앞뒤 0.8 mm까지)에서 어림한 0.4 mm다."""
        h, gone = self.hidden, self.sent + self._local(self.drift)
        return (
            h["aim_out_mm"] + gone[0] + float(self.seen.normal(0.0, 0.4)),
            h["aim_v_mm"] + gone[1] + float(self.seen.normal(0.0, 0.4)),
            h["aim_deg"] + self.turned + float(self.seen.normal(0.0, SEEN_DEG)),
        )

    def _local(self, mm: F) -> F:
        out, v = self.ways(self.end_)
        return np.array([mm @ out, mm @ v, mm[2]])

    # ---- 손짓 ----

    def step(self, action: int) -> None:
        assert not self.done and self.mask()[action], (action, self.phase)
        self.k += 1
        if action < SPOTS:
            self._reach(action // 3, action % 3 - 1)
        elif action in (LEFT, RIGHT):
            self._twist(TURN_DEG if action == LEFT else -TURN_DEG)
        elif action < RELEASE:
            way = {
                DOWN1: (0, 0, -1),
                DOWN4: (0, 0, -4),
                UP2: (0, 0, 2),
                OUT: (1, 0, 0),
                IN: (-1, 0, 0),
                FAR: (0, 1, 0),
                NEAR: (0, -1, 0),
            }[action]
            self._move(np.asarray(way, dtype=np.float64), FAST if action in (DOWN4, UP2) else SLOW)
        elif action == RELEASE:
            self._release()
        elif action in (TUCK2, TUCK6, PRESS):
            self._tuck(6.0 if action == TUCK6 else 2.0, "side" if action == PRESS else "end")
        if self.w is not None and not np.isfinite(self.w.data.qpos).all():
            self.done, self.result = True, "broken"
            return
        if action == KEEP:
            assert self.w is not None
            self.w.go(self.w.where + UP * 0.03, 0.02)
            self.w.run(0.2)
        if action == DONE:
            self._leave()
        self._note(action)
        if self.done:
            return
        if self.truth("down") > 0:
            self._finish("fell")
        elif action == KEEP:
            self._finish("kept")
        elif self.phase == HOVERING and self._lost():
            assert self.w is not None
            self.w.run(0.5)
            self._finish(self._where())
        elif self.phase == AFTER and (action == DONE or self._where() != "placed"):
            self._finish(self._where())
        elif self.k >= MOST_DECISIONS:
            self._finish(self._where() if self.phase == AFTER else "kept")

    @property
    def held(self) -> Slot:
        return (self.layer, self.index)

    def _reach(self, end: int, spot_v: int) -> None:
        """고른 자리 위 `LIFT_MM`에 든 블록을 가져간다: 손은 믿는 자리에 팔의 틀림만큼 벗어나 서고, 블록은 손에 물린 대로 있다."""
        h, t, g = self.hidden, self.t, self.grasp
        self.end_, self.spot_v = end, spot_v
        out, v = self.ways(end)
        self.index = spot_v * self._sign(v)
        self.goal = self.target(end, spot_v)
        believed = groove_grasp() if self.groove else side_grasp(g.side)
        self.out0 = tw.rotz(np.radians(h["aim_deg"])) @ out
        R = hand_frame(self.out0, g.side, self.groove)
        # 믿는 관계로 셈한 손의 자리에 팔의 틀림을 더한다. 블록의 자리는 진짜 관계에서 나온다
        nominal = hand_frame(out, g.side, self.groove)
        at = self.goal - nominal @ believed.T[:3, 3]
        at = at + (out * h["aim_out_mm"] + v * h["aim_v_mm"]) * MM
        at = at + UP * (LIFT_MM + h["aim_up_mm"]) * MM
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = R @ g.T[:3, :3], at + R @ g.T[:3, 3]
        self.arm0, self.reach0 = at, R @ g.T[:3, 3]
        self.R = R
        # 블록의 두께와 모양을 새 자리의 이름으로 옮긴다
        books: list[dict[Slot, Any]] = [t.thick, t.top, t.ends]
        for book in books:
            if self.block in book and self.block != self.held:
                book[self.held] = book.pop(self.block)
        t.poses[self.held] = B
        thick = t.thick.get(self.held, tw.THICK)
        if self.groove:
            opening = 0.0
        else:
            opening = min(thick + (2 * abs(float(g.T[0, 3])) + 1.0e-3), OPEN_MM * MM)
        k = 800.0 * h["palm"]
        self.w = HandWorld(
            t,
            frozen=self.frozen,
            hand=tw.Hand(R=R, at=at, opening=opening, k_move=(k, 500.0 * h["palm"], k)),
            contact_s=self.contact_s,
        )
        hit = [s for s in self.w.hand_hits(1e-3) if s != self.held]
        self.phase = HOVERING
        if hit:
            self.start = self.w.snapshot()
            self._note(-1)
            self._finish("no-room")
            return
        # 집은 뒤를 다시 만드는 것이라, 손가락이 물 때까지는 든 블록의 무게를 받쳐 준다 (안 그러면 홈에서 빠져 떨어진다)
        body = self.w.ids[self.held]
        weight = float(self.w.model.body_mass[body]) * 9.81
        self.w.data.xfrc_applied[body, 2] = weight if self.groove else 0.0
        self.w.close_to((GROOVE_IN_MM if self.groove else h["width_mm"]) * MM, 0.02)
        self.w.data.xfrc_applied[body, 2] = 0.0
        self.w.run(0.3)
        self.start = self.w.snapshot()
        before = {s: T for s, T in t.poses.items() if s in self.start and s != self.held}
        if tw.fallen(before, self.start):
            self.unstable = True  # 앞 단계가 남긴 탑이 서 있지 못한 것이다
            self._finish("fell")

    def _base(self) -> tuple[F, float]:
        """손 밑동을 둘 자리와 비튼 각 [rad]: 보낸 양 + 팔이 벗어난 양. 비틀 때는 든 블록의 가운데가 제자리에 남게 밑동을 옮긴다."""
        out, v = self.ways(self.end_)
        a = np.radians(self.turned)
        arm = self.reach0 + (0.0 if self.groove else 1.0) * self.R[:, 2] * WRIST
        shift = arm - tw.rotz(a) @ arm
        to = (
            self.arm0
            + (out * self.sent[0] + v * self.sent[1] + UP * self.sent[2] + self.drift) * MM
        )
        return to + shift, float(a)

    def _stray(self, way: F, mm: float) -> F:
        """팔이 way로 mm만큼 가며 벗어난 양 [mm]: 실물 밀기 기록의 걸음 차를 이어 쓴다 (가는 쪽, 옆, 위)."""
        n = max(1, round(mm))
        a, b = np.array(self.arm.push(self.trace)), np.array(self.arm.push(self.trace + n))
        self.trace += n
        side = np.cross(UP, way) if abs(way[2]) < 0.5 else self.ways(self.end_)[0]
        d = b - a
        return way * d[0] + side * d[1] + np.cross(way, side) * d[2]

    def _go(self, speed: float, a0: float) -> None:
        assert self.w is not None
        to, a = self._base()
        joint, sign = ("turn/z", -1.0) if self.groove else ("turn/x", 1.0)
        self.w.go(to, speed, joint, sign * np.radians(a0), sign * a)
        self._settle(0.3)

    def _move(self, way: F, speed: float) -> None:
        out, v = self.ways(self.end_)
        mm = float(np.linalg.norm(way))
        self.sent = self.sent + way
        self.drift = self.drift + self._stray((out * way[0] + v * way[1] + UP * way[2]) / mm, mm)
        self._go(speed, self.turned)

    def _twist(self, deg: float) -> None:
        """손목을 비튼다. 각의 틀림은 옆으로 벗어난 양을 손목까지의 팔 길이로 나눈 것이다 (확인 필요: 비틀기 기록이 없다)."""
        before = self.turned
        stray = self._stray(self.ways(self.end_)[0], 1.0)
        self.turn += deg
        self.turned += deg + float(np.degrees(stray @ self.ways(self.end_)[1] * MM / WRIST))
        self._go(SLOW * 2, before)

    def _release(self) -> None:
        """손가락을 벌리고(홈이면 오므리고) 물러난다."""
        w = self.w
        assert w is not None
        w.close_to(0.0 if self.groove else OPEN_MM * MM, 0.02)
        w.run(0.1)
        back = UP * 0.015 if self.groove else -self.R[:, 2] * BACK_MM * MM
        w.move_base(w.where + back, 0.04)
        self.phase = AFTER
        self._settle(1.0)

    def _tuck(self, mm: float, kind: str) -> None:
        """오므린 손가락으로 블록을 민다: end는 나온 끝면을 안으로, side는 바깥 옆면을 안쪽 이웃 쪽으로."""
        assert self.w is not None
        out, v = self.ways(self.end_)
        T = self.w.at(self.held)
        length = along(T, out)
        if kind == "side":
            way = -v * float(self.spot_v)
            half = tw.WIDTH / 2
        else:
            # 옆에서 물어 놓은 블록은 문 쪽 끝을, 홈으로 놓은 블록은 더 나온 끝을 민다
            sign = -1.0 if self.groove and (T[:3, 3] - self.goal) @ out < 0.0 else 1.0
            way, half = -length * sign, tw.LENGTH / 2
        first = self.pusher != kind
        if first:
            ex.carry(self.t, self.w)
            gap = 4.0 + self.hidden["face_mm"]
            if self.groove:
                R = self.R
                reach = 0.008 if kind == "end" else 0.0065
                at = T[:3, 3] - way * (half + reach + gap * MM)
                at[2] = self.support + 0.008
            else:
                R = hand_frame(length, self.grasp.side, False)
                # 손가락 옆면에서 안쪽으로 가장 나온 모서리를 끝면 한가운데에 댄다 (갈래 007 `tower_tuck.corner`)
                y = R[:, 1] * (1.0 if R[:, 1] @ way > 0 else -1.0)
                corner = max(
                    (y * a + R[:, 2] * b for a, b in ((0.0065, -0.0045), (0.004, 0.005))),
                    key=lambda c: float(c @ way),
                )
                at = T[:3, 3] - way * (half + gap * MM) - corner
                at[2] = T[2, 3] + 0.003
            k = 800.0 * self.hidden["palm"]
            self.w = HandWorld(
                self.t,
                frozen=self.frozen,
                hand=tw.Hand(R=R, at=at, opening=0.0, k_move=(k, 500.0 * self.hidden["palm"], k)),
                contact_s=self.contact_s,
            )
            self.pusher = kind
            mm_go = 4.0 + mm
        else:
            mm_go = mm
        self.push_way = way if first else self.push_way
        stray = self._stray(self.push_way, mm_go)
        self.w.move_base(self.w.where + (self.push_way * mm_go + stray) * MM, 0.02)
        self.tucked += mm
        self._settle(0.4)

    def _leave(self) -> None:
        """다 했다: 민 손을 물리고 탑이 서기를 기다린다."""
        assert self.w is not None
        if self.pusher:
            self.w.move_base(self.w.where - self.push_way * 0.01, 0.04)
        self._settle(1.0)

    def _settle(self, most: float) -> None:
        assert self.w is not None
        m, d = self.w.model, self.w.data
        quiet = 0
        for i in range(round(most / m.opt.timestep)):
            mujoco.mj_step(m, d)
            quiet = quiet + 1 if float(np.abs(d.qvel).max()) < 2e-3 else 0
            if i >= 60 and quiet >= 30:
                break
        self.speed = self._moving()
        if self.speed > ex.MOVING_MM_S * 2:
            self.w.run(0.6)

    def _moving(self) -> float:
        """든 블록 말고 가장 빠른 블록의 빠르기 [mm/s]."""
        w, worst = self.w, 0.0
        assert w is not None
        for s, body in w.ids.items():
            if s == self.held and self.phase != AFTER:
                continue
            adr = int(w.model.jnt_dofadr[w.model.body_jntadr[body]])
            v = w.data.qvel[adr : adr + 6]
            worst = max(worst, float(np.linalg.norm(v[:3]) + np.linalg.norm(v[3:]) * tw.LENGTH / 2))
        return worst / MM

    def _lost(self) -> bool:
        """든 블록이 손에서 빠졌나."""
        assert self.w is not None
        d = self.w.at(self.held)[:3, 3] - self.w.data.body("palm").xpos
        return float(np.linalg.norm(d)) > GONE_MM * MM

    def _where(self) -> str:
        """손을 떠난 블록이 어디에 있나: 제 층에 누웠나(placed), 이웃에 걸쳤거나 15° 넘게 돌았나(askew), 탑에서 떨어졌나(dropped)."""
        assert self.w is not None
        T = self.w.at(self.held)
        gap = bottom(T, self.t.thick.get(self.held, tw.THICK)) - self.support
        if abs(T[2, 2]) < np.cos(np.radians(30.0)) or gap < -tw.THICK / 2:
            return "dropped"
        tilt = float(np.degrees(np.arccos(min(1.0, abs(float(T[2, 2]))))))
        turned = abs(float(along(T, self.axis) @ self.axis)) < np.cos(np.radians(15.0))
        high = T[2, 3] - self.goal[2] > tw.THICK / 3
        return "askew" if high or tilt > 5.0 or turned else "placed"

    # ---- 적기 ----

    def _note(self, action: int) -> None:
        row: dict[str, float] = {c: 0.0 for c in COLS}
        end = self.end_
        out, v = self.ways(end)
        taken = self.taken(v)
        row.update(
            phase=self.phase,
            action=action,
            groove=float(self.groove),
            spot_v=self.spot_v,
            end=end,
            layer=self.layer,
            occ_near=float(taken[0]),
            occ_mid=float(taken[1]),
            occ_far=float(taken[2]),
            lean_out=float(self.lean @ out),
            lean_v=float(self.lean @ v),
            near=30.0,
            far=30.0,
        )
        now = dict(self.t.poses)
        if self.w is not None:
            w = self.w
            now.update(w.snapshot())
            T = now[self.held]
            off = (T[:3, 3] - self.goal) / MM
            a = along(T, out)
            lead = float(np.sign(T[:3, 0] @ out) or 1.0)
            shift = {
                s: float(np.linalg.norm(now[s][:3, 3] - self.start[s][:3, 3])) / MM
                for s in w.free
                if s != self.held
            }
            at = float((T[:3, 3] - self.centre) @ v) / MM
            # 손이 든 블록 말고 같은 층의 블록들
            sides = [
                float((now[s][:3, 3] - self.centre) @ v) / MM
                for s in now
                if s[0] == self.layer and s != self.held
            ]
            row.update(
                occ_near=float(any(abs(u + 28.0) < 14.0 for u in sides)),
                occ_mid=float(any(abs(u) < 14.0 for u in sides)),
                occ_far=float(any(abs(u - 28.0) < 14.0 for u in sides)),
                near=min((at - u - 25.0 for u in sides if u < at), default=30.0),
                far=min((u - at - 25.0 for u in sides if u >= at), default=30.0),
                sent_down=-self.sent[2],
                sent_out=self.sent[0],
                sent_v=self.sent[1],
                sent_turn=self.turn,
                off_out=float(off @ out),
                off_v=float(off @ v),
                off_yaw=float(np.degrees(np.arctan2(np.cross(out, a)[2], out @ a))),
                gap=(bottom(T, self.t.thick.get(self.held, tw.THICK)) - self.support) / MM,
                pitch=float(np.degrees(np.arcsin(np.clip(T[2, 0] * lead, -1.0, 1.0)))),
                roll=float(np.degrees(np.arcsin(np.clip(T[2, 1], -1.0, 1.0)))),
                top_moved=max((shift[s] for s in self.supports if s in shift), default=0.0),
                moved=max(shift.values(), default=0.0),
                down=float(len(tw.fallen(self.start, {**self.start, **w.snapshot()}, self.held))),
                stick=float((T[:3, 3] - self.centre) @ out) / MM,
                tucked=self.tucked,
                width=float(
                    w.data.joint("up").qpos[0]
                    - w.data.joint("down").qpos[0]
                    + (w.hand.opening if w.hand else 0.0)
                )
                / MM,
                hand_up=w.bend("move/z" if self.groove else "move/x") / MM,
                speed=self.speed,
            )
        self.rows.append([float(row[c]) for c in COLS])
        self.reads.append(self.looks.read(np.asarray(self.rows[-1]))[0])
        # 마스크는 방금 읽은 것까지 보고 정한다 (`pressed`)
        self.rows[-1][COLS.index("mask")] = float(
            sum(1 << i for i, ok in enumerate(self.mask()) if ok)
        )
        pose = np.zeros((len(ORDER), 7), np.float32)
        for i, s in enumerate(ORDER):
            if s in now:
                pose[i, :3], pose[i, 3:] = now[s][:3, 3], tw.quat(now[s][:3, :3])
        self.poses.append(pose)
        hand = np.zeros(7, np.float32)
        if self.w is not None:
            b = self.w.data.body("palm")
            hand = np.concatenate([b.xpos, b.xquat]).astype(np.float32)
        self.hands.append(hand)

    def _finish(self, result: str) -> None:
        if self.done:
            return
        self.done, self.result = True, result
        assert self.w is not None
        ex.carry(self.t, self.w)
        r = dict(zip(COLS, self.rows[-1], strict=True))
        self.end = {
            "over_v_mm": round(abs(r["off_v"]), 2),
            "off_v_mm": round(r["off_v"], 2),
            "off_out_mm": round(r["off_out"], 2),
            "yaw_deg": round(r["off_yaw"], 2),
            "stick_mm": round(r["stick"], 2),
            "others_mm": round(r["moved"], 2),
        }
        if result not in ("placed", "askew"):
            self.t.poses.pop(self.held, None)

    def pack(self) -> dict[str, Any]:
        rows = np.asarray(self.rows, dtype=np.float32)
        rows[-1, COLS.index("mask")] = 0.0
        return {
            "rows": rows,
            "reads": np.asarray(self.reads, dtype=np.float32),
            "poses": np.stack(self.poses),
            "hands": np.stack(self.hands),
            "meta": {
                "world": self.world,
                "layer": self.layer,
                "place": self.index,
                "groove": self.groove,
                "spot_v": self.spot_v,
                "end": self.end_,
                "result": self.result,
                "decisions": len(self.rows) - 1,
                **self.end,
                "tucked_mm": self.tucked,
                "lean_mm": round(float(np.linalg.norm(self.lean)), 2),
                "unstable": self.unstable,
                "hidden": {k: round(x, 3) for k, x in self.hidden.items()},
                "grasp": [round(float(x), 5) for x in self.grasp.T[:3].ravel()],
                "side": self.grasp.side,
                "frozen": len(self.frozen),
            },
        }


def drawn_grasp(rng: np.random.Generator) -> Grasp:
    """무는 틀림을 새로 뽑은 관계 (`extract.Attempt`의 물기와 같은 흩어짐)."""
    return side_grasp(
        float(rng.choice((-1.0, 1.0))),
        BITE_MM + float(rng.normal(0.0, 1.0)),
        PAST_MM + float(rng.normal(0.0, 1.0)),
        TOWARD_DEG + float(rng.normal(0.0, 2.0)),
        float(rng.normal(0.0, 0.35)),
    )


# ---- 책상에서 집기 ----

PICK_READ = ("tilt", "hidden", "leaned", "gap", "touching", "left", "away")
"""집을 후보마다 보는 것: 기운 각 [°], 홈이 다른 블록에 가려졌나, 기운 블록이 닿아 있나, 가장 가까운 이웃과의 틈 [mm], 붙은 이웃 수,
남은 블록 수, 집는 자리 가운데에서 떨어진 거리 [mm]"""
PICK_MM, PICK_DEG = 1.0, 0.76
"""홈에 맞춰 선 뒤 남은 틀림의 표준편차: 자리는 12-08 실물의 가까운 보기(사진마다 ±1 mm, 맞춤 기준 1.8 mm), 각은 `SEEN_DEG`와 치우침"""


def pick_reads(
    table: dict[Slot, F], t: tw.Tower, rng: np.random.Generator
) -> dict[Slot, NDArray[np.float32]]:
    """책상의 블록마다 `PICK_READ`. 틈과 각에는 읽기의 잡음을 섞는다."""
    out = {}
    half = np.array([tw.LENGTH, tw.WIDTH]) / 2
    grid = np.array([(x, y) for x in np.linspace(-0.5, 0.5, 13) for y in (-0.5, 0.0, 0.5)])
    for s, T in table.items():
        tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1.0, 1.0))))
        near, touching, leaned, hidden = 40.0, 0, False, False
        for k, other in table.items():
            if k == s:
                continue
            edge = (grid * 2 * half) @ other[:3, :2].T + other[:3, 3]
            local = (edge - T[:3, 3]) @ T[:3, :3]
            gap = np.maximum(np.abs(local[:, :2]) - half, 0.0)
            d = float(np.linalg.norm(gap, axis=1).min()) / MM
            near = min(near, d)
            touching += d < 1.5
            tipped = abs(float(other[2, 2])) < np.cos(np.radians(5.0))
            leaned |= bool(tipped and d < 3.0)
            over = (np.abs(local[:, 0]) < 0.012) & (np.abs(local[:, 1]) < 0.010)
            hidden |= bool((over & (local[:, 2] > 0.0)).any())
        out[s] = np.array(
            [
                tilt + rng.normal(0.0, SEEN_DEG),
                float(hidden),
                float(leaned),
                min(near + rng.normal(0.0, NOISE.side), 40.0),
                touching,
                len(table),
                np.linalg.norm(T[:2, 3]) / MM,
            ],
            dtype=np.float32,
        )
    return out


def pick_features(read: NDArray[np.float32]) -> NDArray[np.float32]:
    return read / np.array([10.0, 1.0, 1.0, 10.0, 2.0, 6.0, 70.0], dtype=np.float32)


def pick(
    table: dict[Slot, F], s: Slot, t: tw.Tower, rng: np.random.Generator, traces: ex.Traces
) -> tuple[str, Grasp | None, float]:
    """책상의 블록 s를 홈으로 집어 든다: (끝, 손 안의 자세, 다른 블록이 움직인 거리 [mm]). table은 집은 뒤의 모습으로 고친다.

    끝: got, missed(손끝이 홈에 안 들어가거나 기댄 블록에 걸려 도로 올렸다), slipped(벌렸는데 들리지 않았다),
    broken(물리가 터졌다. 배우는 데 쓰지 않는다)."""
    desk = tw.Tower(dict(table), {}, t.friction, t.spring, t.extra, {}, t.thick, t.top, t.ends)
    T = table[s]
    err = rng.normal(0.0, PICK_MM, 2) * MM
    x = tw.rotz(np.radians(rng.normal(0.0, PICK_DEG))) @ ex.flat(T[:3, 0])
    R = hand_frame(x, 1.0, True)
    top = T[:3, 3] + T[:3, 2] * t.thick[s] / 2
    at = top + T[:3, 0] * err[0] + T[:3, 1] * err[1]
    at = at + UP * (0.012 - GROOVE_BELOW_MM * MM)
    high = at + UP * 0.035  # 기댄 블록의 들린 끝보다 위에서 내려온다
    k = 800.0 * float(np.exp(rng.uniform(0.0, np.log(3.75))))
    w = HandWorld(desk, hand=tw.Hand(R=R, at=high, opening=0.0, k_move=(k, k * 0.6, k)))
    arm = ex.Arm(rng, traces)
    w.run(0.3)
    before = w.snapshot()
    w.move_base(at, 0.06)
    result = "missed" if abs(w.bend("move/z")) > 2.5e-3 else "got"  # 기댄 블록에 걸렸다
    for n in range(1, 7):
        if result != "got":
            break
        along_, side, up = arm.push(2 * n)
        stray = -UP * along_ + R[:, 0] * side + R[:, 1] * up
        w.move_base(at + (stray - UP * 2.0 * n) * MM, 0.02)
        if abs(w.bend("move/z")) > 2.5e-3:
            result = "missed"  # 손끝이 윗면에 걸렸다: 더 누르지 않는다
            break
    if result == "got":
        w.close_to(GROOVE_IN_MM * MM, 0.02)
        w.run(0.1)
    w.move_base(w.where + UP * 0.03, 0.03)
    w.run(0.2)
    now = w.snapshot()
    others = [float(np.linalg.norm(now[o][:3, 3] - before[o][:3, 3])) / MM for o in table if o != s]
    if not all(np.isfinite(T).all() for T in now.values()) or max(others, default=0.0) > 300.0:
        return "broken", None, 0.0  # 물리가 터졌다: table은 그대로 두고 배우는 데 쓰지 않는다
    H = np.eye(4)
    H[:3, :3] = w.data.body("palm").xmat.reshape(3, 3)
    H[:3, 3] = w.data.body("palm").xpos
    held = float(np.linalg.norm(now[s][:3, 3] - H[:3, 3])) < 0.02 and now[s][2, 3] > 0.025
    if result == "got" and not held:
        result = "slipped"
    table.update(now)
    grasp = None
    if result == "got":
        table.pop(s)
        B = now[s]
        if B[:3, 0] @ x < 0.0:
            B[:3, :2] *= -1.0
        grasp = Grasp(np.linalg.inv(H) @ B, 1.0, True)
    return result, grasp, max(others, default=0.0)


PICK_SCORE = {"got": 1.0, "missed": -0.3, "slipped": -0.3, "broken": 0.0}


def pick_score(result: str, others_mm: float) -> float:
    """집기 하나의 점수: 집었으면 1, 못 집으면 -0.3, 둘레를 흩뜨린 만큼 뺀다."""
    return PICK_SCORE[result] - min(0.02 * others_mm, 0.5)


def choose_block(
    reads: dict[Slot, NDArray[np.float32]],
    tried: dict[Slot, int],
    who: str,
    rng: np.random.Generator,
) -> Slot:
    """다음에 집을 블록. any(아무것이나), rule(12-08 판의 차례: 홈이 보이고 눕고 기운 블록이 안 닿은 것부터, 덜 해 본 것부터),
    <npz>(집기의 값 망)."""
    slots = list(reads)
    if who == "any":
        return slots[int(rng.integers(len(slots)))]
    if who == "rule":
        c = PICK_READ.index
        return min(
            slots,
            key=lambda s: (
                tried.get(s, 0),
                reads[s][c("hidden")] > 0,
                reads[s][c("tilt")] > 5.0,
                reads[s][c("leaned")] > 0,
                -reads[s][c("gap")],
            ),
        )
    if who not in _PICKERS:
        _PICKERS[who] = sn.QPolicy(who)
    q = _PICKERS[who]
    value = {
        s: float(q.values(pick_features(r)).mean()) - 0.3 * tried.get(s, 0)
        for s, r in reads.items()
    }
    return max(slots, key=lambda s: value[s])


_PICKERS: dict[str, sn.QPolicy] = {}


# ---- 점수 ----


@dataclass(frozen=True)
class Reward:
    """시도 하나의 점수. 떨어뜨린 끝은 빼기(`senses.Reward`)와 같은 -5다."""

    placed: float = 1.0
    fell: float = -5.0
    dropped: float = -1.0
    """든 블록이 탑 밖으로 떨어졌다: 뺀 것이 헛일이 된다"""
    askew: float = -0.5
    kept: float = -0.3
    look: float = -0.005
    side_per_mm: float = 0.03
    stick_per_mm: float = 0.01
    yaw_per_deg: float = 0.02
    others_per_mm: float = 0.05
    most: float = 0.8

    def end(self, m: dict[str, Any]) -> float:
        if m["result"] in ("fell", "broken"):
            return self.fell
        if m["result"] != "placed":
            return {"dropped": self.dropped, "askew": self.askew}.get(m["result"], self.kept)
        off = (
            self.side_per_mm * abs(m["off_v_mm"])
            + self.stick_per_mm * abs(m["stick_mm"])
            + self.yaw_per_deg * abs(m["yaw_deg"])
            + self.others_per_mm * m["others_mm"]
        )
        return self.placed - min(off, self.most)


# ---- 손짓을 고르는 쪽 ----

Chooser = Callable[[Placement, np.random.Generator], int]


def _seen(at: Placement, key: str, n: int = 1) -> float:
    """같은 단계에서 읽은 마지막 n걸음의 가운데 값 (안 읽힌 것은 뺀다)."""
    a = np.asarray(at.reads)
    v = a[a[:, READ.index("phase")] == at.phase, READ.index(key)]
    v = v[~np.isnan(v)][-n:]
    return float(np.median(v)) if len(v) else 0.0


def _stopped(at: Placement, steps: int = 2) -> float:
    """마지막 steps걸음에 내려보낸 양 가운데 틈이 줄지 않은 양 [mm]."""
    a = np.asarray(at.reads)
    a = a[a[:, READ.index("phase")] == HOVERING][-(steps + 1) :]
    a = a[~np.isnan(a[:, READ.index("gap")])]
    if len(a) < 2:
        return 0.0
    d = a[-1] - a[0]
    return float(d[READ.index("sent_down")] + d[READ.index("gap")])


def rule_spot(at: Placement) -> int:
    """갈래 007의 자리 고르기: 무게 중심이 받침 끝에서 가장 깊이 드는 자리. 처음 쌓기는 가운데, −1, +1 차례다."""
    mask = at.mask()
    best, pick = -np.inf, int(np.flatnonzero(mask)[0])
    for k in np.flatnonzero(mask[:SPOTS]):
        end, v = int(k) // 3, int(k) % 3 - 1
        out, far = at.ways(end)
        off = (at.target(end, v) - at.centre) / MM
        room = min(37.5 - abs(float(off @ out)), 37.5 - abs(float(off @ far)))
        if room > best + 0.05:
            best, pick = room, int(k)
    return pick


@dataclass
class Rule:
    """지금 실물 프로그램이 하는 방식 (갈래 007 `tower_place`, `tower_tuck`): 놓기 앞에서 한 번 재어 옮기고, 셈한 높이의 1 mm 위까지
    (또는 멈춘 것이 보일 때까지) 내려가 놓는다. 내려가는 동안에는 고치지 않는다.

    look이면 손만 재는 대신 든 블록과 자리의 어긋남을 보고 옮긴다: 실물 프로그램에는 아직 없는 것이고, 배운 것과 같은 것을 보는 규칙이다.
    tuck은 12-24에 넣은 밀어 넣기다. 12-23에 실물에서 한 번 놓았을 때는 없었고, 실물에서 돌려 본 적이 없다."""

    look: bool = False
    tuck: bool = False
    plan: list[int] = field(default_factory=list)
    stop: float | None = None
    """처음 선 높이 (셈한 높이에서 위로) [mm]"""

    def __call__(self, at: Placement, rng: np.random.Generator) -> int:
        mask = at.mask()
        if at.phase == CHOOSING:
            return rule_spot(at)
        if at.phase == HOVERING:
            if at.k == 1:
                off = (
                    tuple(_seen(at, key) for key in ("off_out", "off_v", "off_yaw"))
                    if self.look
                    else at.aim()
                )
                for value, plus, minus in zip(
                    off, (OUT, FAR, LEFT), (IN, NEAR, RIGHT), strict=True
                ):
                    self.plan += [minus if value > 0 else plus] * min(round(abs(value)), 8)
                self.plan += [DOWN4] * 3
            while self.plan:
                if mask[self.plan[0]]:
                    return self.plan.pop(0)
                self.plan.pop(0)
            if not mask[DOWN1]:
                return RELEASE  # 더 누를 수 없다: 닿은 것이다
            left = LIFT_MM + float(at.sent[2])
            # 처음 쌓기는 닿을 때까지 3 mm 더 내려간다 (params [stack] overshoot_mm)
            if left <= (-3.0 if at.groove else 1.0):
                return RELEASE
            if _stopped(at) > 1.4 and left <= 7.0 and mask[UP2]:
                # 셈한 높이에서 2 mm 안이면 바로 닿은 것으로 보고, 멀면 올렸다 내려와 같은 데서 또 서야 닿은 것이다 (`touch_down`)
                sure = left <= 2.0 or (self.stop is not None and abs(left - self.stop) <= 2.0)
                self.stop = left
                self.plan = [RELEASE] if sure else [DOWN1, DOWN1]
                return UP2
            if _stopped(at, 4) > 3.0 and left > 7.0:
                return KEEP  # 셈한 높이보다 한참 위에서 걸렸다: 이웃에 걸친 것이다
            return DOWN1
        if at.pusher == "" and not self.plan and self.tuck and not at.groove:
            run = _seen(at, "stick") - 4.0
            if run >= 6.0:
                self.plan = [TUCK6] * int(run // 6) + [TUCK2] * int(run % 6 // 2)
        return self.plan.pop(0) if self.plan and mask[self.plan[0]] else DONE


@dataclass
class Habit:
    """손짓을 고르는 버릇 하나. 연습 기록을 넓게 모으려고 시도마다 새로 뽑는다: 어느 버릇이 좋은지는 기록에서 배운다."""

    spot: str
    side_ok: float
    out_ok: float
    yaw_ok: float
    """이 안이면 고치지 않는다 [mm, °]"""
    shift_out: float
    shift_v: float
    """겨눈 자리에서 일부러 비켜 두는 양 [mm]"""
    looks: int
    """몇 걸음의 읽기를 모아 보나"""
    fix_at: float
    """틈이 이만큼 될 때까지 내려간 뒤에 고친다 [mm] (20이면 뜬 자리에서 바로)"""
    far: float
    """4 mm 내리기를 고르는 몫"""
    let_go: float
    """틈이 이만큼이면 놓는다 [mm]"""
    stop: float
    """이만큼 멈춘 것이 보이면 닿은 것으로 본다 [mm]"""
    relief: float
    """닿았을 때 올렸다 놓는 몫"""
    leave: float
    """밀어 넣고 남기는 길이 [mm] (99면 밀지 않는다)"""
    wide: float
    """밀어 넣을 때 6 mm 걸음의 몫"""
    give_up: float
    """이만큼 벗어나 있으면 그만둔다 [mm]"""
    eps: float

    @staticmethod
    def draw(rng: np.random.Generator) -> "Habit":
        return Habit(
            spot=str(rng.choice(("rule", "any", "any"))),
            side_ok=float(rng.choice((0.6, 1.0, 2.0, 4.0, 99.0), p=(0.3, 0.3, 0.2, 0.1, 0.1))),
            out_ok=float(rng.choice((0.6, 1.0, 2.0, 4.0, 99.0), p=(0.2, 0.3, 0.2, 0.15, 0.15))),
            yaw_ok=float(rng.choice((0.7, 1.2, 2.5, 99.0))),
            shift_out=float(rng.choice((0.0, 0.0, rng.uniform(-8.0, 5.0)))),
            shift_v=float(rng.choice((0.0, 0.0, rng.uniform(-6.0, 6.0)))),
            looks=int(rng.choice((1, 2, 4))),
            fix_at=float(rng.choice((20.0, 20.0, 8.0, 3.0))),
            far=float(rng.choice((0.3, 0.7, 1.0))),
            let_go=float(rng.choice((-1.0, 0.0, 0.5, 1.5, 3.0, 6.0))),
            stop=float(rng.choice((0.8, 1.4, 2.5))),
            relief=float(rng.choice((0.0, 0.5, 1.0))),
            leave=float(rng.choice((99.0, 12.0, 6.0, 4.0, 1.0, -3.0))),
            wide=float(rng.choice((0.2, 0.6, 1.0))),
            give_up=float(rng.choice((99.0, 99.0, 10.0, 5.0))),
            eps=float(rng.choice((0.0, 0.03, 0.1))),
        )

    @staticmethod
    def near(rng: np.random.Generator) -> "Habit":
        """쓸 만한 범위에서만 뽑은 버릇: 넓은 버릇(`draw`)의 기록에는 어긋남을 끝까지 고친 시도가 드물다."""
        return Habit(
            spot=str(rng.choice(("rule", "any"))),
            side_ok=float(rng.choice((0.6, 1.0, 1.5, 3.0))),
            out_ok=float(rng.choice((0.6, 1.0, 2.0, 4.0))),
            yaw_ok=float(rng.choice((0.7, 1.2, 2.5))),
            shift_out=float(rng.choice((0.0, 0.0, rng.uniform(-12.0, 0.0)))),
            shift_v=0.0,
            looks=int(rng.choice((1, 2, 4))),
            fix_at=float(rng.choice((20.0, 8.0, 3.0))),
            far=float(rng.choice((0.7, 1.0))),
            let_go=float(rng.choice((-1.0, 0.0, 0.5, 1.5))),
            stop=float(rng.choice((1.4, 2.5))),
            relief=float(rng.choice((0.0, 1.0, 1.0))),
            leave=float(rng.choice((99.0, 12.0, 6.0, 4.0))),
            wide=float(rng.choice((0.0, 0.5, 1.0))),
            give_up=99.0,
            eps=float(rng.choice((0.0, 0.05, 0.12))),
        )

    def __call__(self, at: Placement, rng: np.random.Generator) -> int:
        mask = at.mask()
        if rng.random() < self.eps:
            return int(rng.choice(np.flatnonzero(mask)))
        if at.phase == CHOOSING:
            if self.spot == "rule":
                return rule_spot(at)
            return int(rng.choice(np.flatnonzero(mask[:SPOTS])))
        if at.phase == HOVERING:
            a = np.asarray(at.reads)
            seen = ~np.isnan(a[a[:, READ.index("phase")] == HOVERING, READ.index("gap")])
            # 한 번도 못 읽었으면 셈한 높이로 안다 (0으로 알면 뜬 자리에서 놓아 버린다)
            gap = _seen(at, "gap", 2) if seen.any() else LIFT_MM + float(at.sent[2])
            off = [
                _seen(at, "off_out", self.looks) - self.shift_out,
                _seen(at, "off_v", self.looks) - self.shift_v,
                _seen(at, "off_yaw", self.looks),
            ]
            if abs(off[1]) > self.give_up:
                return KEEP
            if gap <= self.fix_at + 1.0 or self.fix_at >= 20.0:
                keys = ((OUT, IN), (FAR, NEAR), (LEFT, RIGHT))
                for x, ok, (plus, minus) in zip(
                    off, (self.out_ok, self.side_ok, self.yaw_ok), keys, strict=True
                ):
                    if abs(x) > ok:
                        return minus if x > 0 else plus
            last = int(at.rows[-1][COLS.index("action")])
            touched = _stopped(at) > self.stop and gap < 6.0  # 더 높은 데서는 팔이 덜 간 것이다
            if (
                gap <= self.let_go + 0.3
                or touched
                or not mask[DOWN1]
                or (last == UP2 and gap < 4.0)
            ):
                # 눌린 채 놓으면 튄다: 기록 846번에 5 %, 0.3 ~ 2 mm 띄워 놓으면 450번에 0.6 %가 무너지거나 떨어졌다
                press = touched or gap < 0.5 or not mask[DOWN1]
                up = press and mask[UP2] and last != UP2 and rng.random() < self.relief
                return UP2 if up else RELEASE
            return DOWN4 if gap > 6.0 and mask[DOWN4] and rng.random() < self.far else DOWN1
        if at.groove:
            if self.leave < 90.0 and abs(_seen(at, "off_out", 2)) > 2.0 and mask[TUCK2]:
                return TUCK2
            if self.leave < 5.0 and mask[PRESS] and rng.random() < 0.5:
                return PRESS
            return DONE
        run = _seen(at, "stick", 2) - self.leave
        if run < 1.5 or self.leave > 90.0 or not mask[TUCK2]:
            return DONE
        return TUCK6 if run > 5.0 and rng.random() < self.wide else TUCK2


class Learned:
    """배운 값 망(`senses.QPolicy`)으로 고른다."""

    def __init__(self, path: str, eps: float = 0.0, doubt: float = 0.0) -> None:
        self.policy, self.eps = sn.QPolicy(path, 0.0, doubt), eps

    def __call__(self, at: Placement, rng: np.random.Generator) -> int:
        if self.eps > 0.0 and rng.random() < self.eps:
            able = [int(a) for a in np.flatnonzero(at.mask()) if a != KEEP]
            return int(
                rng.choice(able)
            )  # 아무거나 고를 때 그만두기는 뺀다: 거기서 끝나 배울 것이 남지 않는다
        return self.policy.pick(features(np.asarray(at.reads)), at.mask(), rng)


GUIDE = Habit(
    spot="rule",
    side_ok=1.0,
    out_ok=1.5,
    yaw_ok=1.2,
    shift_out=0.0,
    shift_v=0.0,
    looks=2,
    fix_at=20.0,
    far=1.0,
    let_go=1.0,
    stop=1.4,
    relief=1.0,
    leave=99.0,
    wide=0.0,
    give_up=99.0,
    eps=0.0,
)
"""배운 값이 넘어서야 할 바탕 버릇: 보고 고친 뒤 닿을 때까지 내려가 살짝 올렸다 놓고, 밀어 넣지 않는다"""


class Guided:
    """바탕 버릇대로 하다가, 다른 손짓의 값이 바탕 손짓의 값보다 margin 넘게 높다고 다섯 망이 모두 말할 때만 바꾼다 (Laroche 2019의
    안전한 정책 개선과 같은 생각). 기록이 적을 때 값 망 하나의 잘못된 짐작을 따라가지 않게 한다.

    after면 놓은 뒤(얼마나 밀어 넣고 언제 그만두나)에만 배운 값을 쓴다. 올렸다 놓기처럼 기록에 드문 손짓은 배울 때 값이 눌려 있어(cql),
    들고 있는 동안에는 바탕의 "올렸다 놓기"를 "더 내리기"로 바꿔 눌린 채 놓았다 (12-25, 연습용 23번에 떨어짐 4)."""

    def __init__(self, path: str, margin: float, eps: float, after: bool = False) -> None:
        self.policy, self.margin, self.eps, self.after = sn.QPolicy(path), margin, eps, after

    def __call__(self, at: Placement, rng: np.random.Generator) -> int:
        mask = at.mask()
        if self.eps > 0.0 and rng.random() < self.eps:
            return int(rng.choice([int(a) for a in np.flatnonzero(mask) if a != KEEP]))
        base = GUIDE(at, rng)
        if self.after and at.phase != AFTER:
            return base
        q = self.policy.values(features(np.asarray(at.reads)))
        better = (q - q[:, base : base + 1]).min(axis=0)
        better[~mask] = -np.inf
        best = int(np.argmax(better))
        return best if better[best] > self.margin else base


_LEARNED: dict[str, Learned | Guided] = {}


def chooser(spec: str, rng: np.random.Generator) -> Chooser:
    """고르는 쪽을 이름으로: habit(시도마다 새 버릇), near(쓸 만한 범위의 버릇), rule(실물 프로그램. 뒤에 +look, +tuck을 붙인다), q|<npz>[|<아무거나 고르는 몫>[|<의심>]],
    base(바탕 버릇 `GUIDE`), guide|<npz>[|<넘어서야 할 값>[|<아무거나 고르는 몫>]],
    after|<npz>…(guide와 같되 놓은 뒤에만 배운 값을 쓴다)."""
    if spec == "habit":
        return Habit.draw(rng)
    if spec == "near":
        return Habit.near(rng)
    if spec.startswith("rule"):
        return Rule(look="+look" in spec, tuck="+tuck" in spec)
    if spec == "base":
        return GUIDE
    if spec.startswith(("guide|", "after|")) and spec not in _LEARNED:
        _, path, *rest = spec.split("|")
        margin, eps = (float(v) for v in [*rest, *("0.05", "0")[len(rest) :]])
        _LEARNED[spec] = Guided(path, margin, eps, spec.startswith("after|"))
    if spec not in _LEARNED:
        _, path, *rest = spec.split("|")
        eps, doubt = (float(v) for v in [*rest, *("0", "0")[len(rest) :]])
        _LEARNED[spec] = Learned(path, eps, doubt)
    return _LEARNED[spec]


# ---- 판 하나 ----

_STARTS: list[dict[str, Any]] = []


def play(job: tuple[int, str, str, int]) -> dict[str, Any]:
    """판 하나 (씨앗, 고르는 쪽, 시작의 종류, 놓을 블록 수의 끝): 탑 하나에 블록을 잇달아 놓는다."""
    seed, who, kind, most = job
    began = time.perf_counter()
    rng, dice = np.random.default_rng([seed, 31]), np.random.default_rng([seed, 32])
    if kind == "out":
        book = _STARTS[0]
        start = out_start(book, seed % len(book["meta"]))
    elif kind == "cut":
        start = cut_start(seed)
    else:
        raise ValueError(kind)
    traces = ex._TRACES[0] if ex._TRACES else ex.Traces.load()
    t = start.tower
    attempts: list[dict[str, Any]] = []
    for n, block in enumerate(start.pool[:most]):
        # 블록마다 난수를 새로 연다: 같은 씨앗이면 누가 고르든 그 블록의 팔 틀림과 무는 틀림이 같다
        own = np.random.default_rng([seed, 31, n])
        grasp = start.grasps.get(block) or drawn_grasp(own)
        at = Placement(t, block, grasp, own, start.world, traces)
        choose = chooser(who, dice)
        tic = time.perf_counter()
        while not at.done:
            at.step(choose(at, dice))
        got = at.pack()
        got["meta"].update(
            seed=start.seed if kind == "out" else seed,
            game=seed,
            attempt=n,
            who=who.split("|")[0],
            kind=kind,
            pulled=len(start.pool),
            habit=asdict(choose) if isinstance(choose, Habit) else {},
            cpu_s=round(time.perf_counter() - tic, 1),
        )
        attempts.append(got)
        if at.result in ("fell", "broken", "askew"):
            break
    del rng
    return {"seed": seed, "attempts": attempts, "cpu_s": round(time.perf_counter() - began, 1)}


PICK_TRIES = 3
"""한 블록을 놓으려고 집어 보는 횟수의 끝 (자리마다)"""


def build(job: tuple[int, str, str, int]) -> dict[str, Any]:
    """흩어진 블록으로 layers층을 쌓는 판 하나 (씨앗, 놓기를 고르는 쪽, 집기를 고르는 쪽, 층 수).

    블록이 떨어지면 집는 자리로 돌려놓고 이어 간다. 쌓은 블록이 무너지거나 걸쳐 놓이면 판이 끝난다."""
    seed, who, picker, layers = job
    began = time.perf_counter()
    start = scatter_start(seed, layers)
    assert start.table is not None
    dice = np.random.default_rng([seed, 42])
    traces = ex._TRACES[0] if ex._TRACES else ex.Traces.load()
    t, table = start.tower, start.table
    waiting = [s for s in start.pool if s not in table]
    attempts: list[dict[str, Any]] = []
    picks: list[dict[str, Any]] = []
    n, total, end = 0, len(start.pool), "built"
    tried: dict[Slot, int] = {}
    kinds = dict(t.thick), dict(t.top), dict(t.ends)
    """블록의 두께와 모양은 처음 이름으로 남겨 둔다: 놓을 때 새 자리의 이름으로 옮겨 가기 때문이다"""
    while len(t.poses) < total:
        n += 1
        if n > 3 * total:
            end = "tired"
            break
        if not table:
            batch, waiting = waiting[:BATCH], waiting[BATCH:]
            bare = tw.Tower({}, {}, t.friction, t.spring, t.extra, {}, *kinds)
            table = scatter(np.random.default_rng([seed, 43, n]), batch, bare)
            waiting += [s for s in batch if s not in table]
            tried = {}
        own = np.random.default_rng([seed, 44, n])
        grasp, block = None, (0, 0)
        for _ in range(PICK_TRIES):
            bare = tw.Tower({}, {}, t.friction, t.spring, t.extra, {}, *kinds)
            reads = pick_reads(table, bare, own)
            block = choose_block(reads, tried, picker, dice)
            result, grasp, others = pick(table, block, bare, own, traces)
            tried[block] = tried.get(block, 0) + 1
            picks.append(
                {
                    "seed": seed,
                    "n": n,
                    "read": [round(float(v), 3) for v in reads[block]],
                    "result": result,
                    "others_mm": round(others, 2),
                }
            )
            if grasp is not None:
                break
        if grasp is None:
            continue
        # 든 블록은 어느 자리의 이름과도 겹치지 않는 이름으로 부른다
        name: Slot = (90, 0)
        for book, kind in zip((t.thick, t.top, t.ends), kinds, strict=True):
            if block in kind:
                book[name] = kind[block]  # pyright: ignore[reportArgumentType]
        at = Placement(t, name, grasp, own, start.world, traces)
        choose = chooser(who, dice)
        tic = time.perf_counter()
        while not at.done:
            at.step(choose(at, dice))
        got = at.pack()
        got["meta"].update(
            seed=seed,
            game=seed,
            attempt=len(attempts),
            who=who.split("|")[0],
            kind="scatter",
            pulled=0,
            habit=asdict(choose) if isinstance(choose, Habit) else {},
            cpu_s=round(time.perf_counter() - tic, 1),
        )
        attempts.append(got)
        if at.result in ("fell", "broken", "askew"):
            end = at.result
            break
        if at.result != "placed":
            waiting.append(block)  # 떨어지거나 그만둔 블록은 다음 흩기에 다시 나온다
    tower = {
        "seed": seed,
        "end": end,
        "laid": len(t.poses),
        "total": total,
        "layers": layers,
        "tries": len(attempts),
        "picks": len(picks),
        "lean_mm": _lean_of(t),
        "cpu_s": round(time.perf_counter() - began, 1),
    }
    return {"seed": seed, "attempts": attempts, "picks": picks, "tower": tower}


def _lean_of(t: tw.Tower) -> float:
    """맨 위층과 맨 아래층의 가운데가 옆으로 벗어난 거리 [mm]."""
    if not t.poses:
        return 0.0
    top = max(s[0] for s in t.poses)
    a, b = (np.mean([T[:2, 3] for s, T in t.poses.items() if s[0] == n], axis=0) for n in (top, 1))
    return round(float(np.linalg.norm(a - b)) / MM, 2)


def write_part(part: Path, games: list[dict[str, Any]]) -> tuple[int, int]:
    """판들을 조각 하나로 쓴다 (`extract.run`과 같은 꼴)."""
    tries = [at for g in games for at in g["attempts"]]
    first = np.cumsum([0] + [len(at["rows"]) for at in tries])
    tmp = part.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        rows=np.concatenate([at["rows"] for at in tries]),
        reads=np.concatenate([at["reads"] for at in tries]),
        poses=np.concatenate([at["poses"] for at in tries]),
        hands=np.concatenate([at["hands"] for at in tries]),
        first=first,
        meta=json.dumps([at["meta"] for at in tries], ensure_ascii=False),
        cols=json.dumps(COLS),
    )
    tmp.replace(part)
    return len(tries), int(first[-1])


def _init(starts: str) -> None:
    if sys.platform == "win32":
        # 낮은 우선순위: 다른 일(원격, 편집기)이 늘 먼저 CPU를 받는다
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    ex._TRACES.append(ex.Traces.load())
    if starts:
        _STARTS.append(read_starts(starts))


def read_starts(path: str) -> dict[str, Any]:
    with np.load(path) as z:
        return {"poses": z["poses"], "hands": z["hands"], "meta": json.loads(str(z["meta"]))}


def starts(o: argparse.Namespace) -> None:
    """빼기 판의 조각에서 블록을 빼낸 끝들을 모은다. one이면 탑(씨앗)마다 하나만 둔다."""
    poses, hands, meta = [], [], []
    seen: set[int] = set()
    for folder in o.folders:
        for p in sorted(Path(folder).rglob("part-*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            with np.load(p) as z:
                book, first = json.loads(str(z["meta"])), z["first"]
                ps, hs = z["poses"], z["hands"]
            # 같은 탑에서는 가장 많이 빼낸 때를 먼저 둔다
            for i in reversed(range(len(book))):
                m = book[i]
                if m["result"] != "out" or (o.one and m["seed"] in seen):
                    continue
                seen.add(m["seed"])
                k = int(first[i + 1]) - 1
                poses.append(ps[k])
                hands.append(hs[k])
                meta.append({k: m[k] for k in ("seed", "world", "layer", "place", "u", "hidden")})
    out = Path(o.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, poses=np.stack(poses), hands=np.stack(hands), meta=json.dumps(meta, ensure_ascii=False)
    )
    print(f"빼낸 뒤의 탑 {len(meta)} (탑 {len(seen)}) → {out}")


def run(o: argparse.Namespace) -> None:
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(o.first, o.first + o.seeds))
    began = time.time()
    with ProcessPoolExecutor(o.jobs, initializer=_init, initargs=(o.starts,)) as pool:
        for a in range(0, len(seeds), o.chunk):
            part = out / f"part-{seeds[a]:07d}.npz"
            if part.exists():
                continue
            some = seeds[a : a + o.chunk]
            if o.kind == "scatter":
                jobs = [(s, o.who, o.picker, o.layers) for s in some]
                games = list(pool.map(build, jobs, chunksize=1))
                part.with_name(part.name.replace("part-", "build-")).with_suffix(
                    ".json"
                ).write_text(
                    json.dumps(
                        {
                            "towers": [g["tower"] for g in games],
                            "picks": [p for g in games for p in g["picks"]],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            else:
                jobs = [(s, o.who, o.kind, o.blocks) for s in some]
                games = list(pool.map(play, jobs, chunksize=1))
            tries, steps = write_part(part, games)
            print(
                f"{min(a + o.chunk, len(seeds))}/{len(seeds)} 판, 시도 {tries}, 걸음 {steps},"
                f" {time.time() - began:.0f} s",
                flush=True,
            )


RESULTS = {
    "placed": "놓임",
    "askew": "걸쳐 놓임",
    "dropped": "든 블록이 떨어짐",
    "fell": "탑의 블록이 떨어짐",
    "kept": "그만둠",
    "no-room": "손 자리 없음",
    "broken": "물리가 터짐",
}


def summary(folder: str | Path) -> dict[str, Any]:
    meta = [m for m in ex.load(folder)["meta"] if not m["unstable"]]
    done = [m for m in meta if m["result"] == "placed"]

    def mid(key: str) -> float | None:
        return round(float(np.median([abs(m[key]) for m in done])), 2) if done else None

    return {
        "tries": len(meta),
        "games": len({m["game"] for m in meta}),
        "results": {k: sum(m["result"] == k for m in meta) for k in RESULTS},
        "score": round(float(np.mean([Reward().end(m) for m in meta])), 4),
        **{k: mid(k) for k in ("off_v_mm", "stick_mm", "yaw_deg", "others_mm")},
        "off_v_p90": round(float(np.percentile([abs(m["off_v_mm"]) for m in done], 90)), 2)
        if done
        else None,
        "decisions": round(float(np.mean([m["decisions"] for m in meta])), 1),
        "cpu_s": round(float(np.mean([m["cpu_s"] for m in meta])), 1),
    }


def read_builds(folder: str | Path) -> dict[str, list[dict[str, Any]]]:
    """쌓기 판의 탑들과 집기들."""
    out: dict[str, list[dict[str, Any]]] = {"towers": [], "picks": []}
    for p in sorted(Path(folder).rglob("build-*.json")):
        book = json.loads(p.read_text(encoding="utf-8"))
        for k, v in out.items():
            v += book[k]
    return out


def show_builds(book: dict[str, list[dict[str, Any]]]) -> None:
    towers, picks = book["towers"], book["picks"]
    done = [b for b in towers if b["end"] == "built"]
    got = sum(p["result"] == "got" for p in picks)
    print(
        f"  쌓기: {towers[0]['layers']}층 {len(towers)}판 가운데 다 쌓음 {len(done)} ({len(done) / len(towers):.0%}),"
        f" 놓인 블록 {sum(b['laid'] for b in towers)}/{sum(b['total'] for b in towers)}"
        f" | 끝: {', '.join(f'{e} {sum(b["end"] == e for b in towers)}' for e in sorted({b['end'] for b in towers}))}"
        f" | 다 쌓은 탑의 맨 위 벗어남(가운데) {np.median([b['lean_mm'] for b in done]) if done else float('nan'):.1f} mm"
        f" | 집기 {got}/{len(picks)} ({got / max(len(picks), 1):.0%})"
    )


def show(o: argparse.Namespace) -> None:
    for folder in o.folders:
        s = summary(folder)
        (Path(folder) / "summary.json").write_text(
            json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        ends = ", ".join(
            f"{RESULTS[k]} {n} ({n / s['tries']:.0%})" for k, n in s["results"].items() if n
        )
        print(
            f"{Path(folder).name}: 판 {s['games']}, 시도 {s['tries']} | {ends} | 점수 {s['score']:+.3f} |"
            f" 어긋남(가운데): 옆 {s['off_v_mm']} (열에 아홉 {s['off_v_p90']}) mm, 나온 길이 {s['stick_mm']} mm,"
            f" 각 {s['yaw_deg']}°, 다른 블록 {s['others_mm']} mm | 결정 {s['decisions']}, {s['cpu_s']}초"
        )
        built = read_builds(folder)
        if built["towers"]:
            show_builds(built)
        if o.each:
            for m in ex.load(folder)["meta"]:
                print(
                    f"  {m['game']}-{m['attempt']} {m['layer']}층 {m['spot_v']:+d}/{m['end']} 기움 {m['lean_mm']}:"
                    f" {RESULTS[m['result']]} 옆 {m['off_v_mm']} 길이 {m['off_out_mm']} 각 {m['yaw_deg']}"
                    f" 나옴 {m['stick_mm']} 다른 {m['others_mm']}{' 처음부터 무너짐' if m['unstable'] else ''}"
                )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--kind", default="cut", choices=["out", "cut", "scatter"])
    r.add_argument("--starts", default="", help="빼낸 뒤의 탑 파일 (out)")
    r.add_argument("--seeds", type=int, default=20)
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--jobs", type=int, default=2)
    r.add_argument("--chunk", type=int, default=20)
    r.add_argument("--blocks", type=int, default=6, help="판 하나에 놓을 블록 수의 끝")
    r.add_argument("--who", default="habit")
    r.add_argument("--picker", default="rule", help="집을 블록을 고르는 쪽: any, rule, <npz>")
    r.add_argument("--layers", type=int, default=4, help="쌓을 층 수 (scatter)")
    r.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("folders", nargs="+")
    s.add_argument("--each", action="store_true", help="시도마다 한 줄씩")
    b = sub.add_parser("starts")
    b.add_argument("folders", nargs="+")
    b.add_argument("--one", action="store_true", help="탑마다 하나만")
    b.add_argument("--out", required=True)
    o = a.parse_args()
    {"run": run, "show": show, "starts": starts}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
