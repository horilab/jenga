"""블록 하나를 빼는 판을 물리에서 걸음마다 고르며 돈다 (갈래 008): 밀기 → 반대쪽 끝을 물기 → 당기기 → 놓기.

`rollout.py`의 책은 밀기만 담고 "더 밀기 / 그만"만 고른다. 12-23 실물에서 탑이 무너진 것은 민 뒤에 물고 당길 때였다. 여기서는 한
시도가 그 끝까지 가고, 걸음마다 아홉 손짓 가운데 하나를 고른다:

    밀기 단계    1 mm 밀기, 4 mm 밀기, 물러 가기(블록이 `GRIP_FROM_MM` 넘게 나왔을 때), 그만두기
    당기기 단계  3 mm 당기기(그대로 / 0.5 mm 낮추며 / 0.5 mm 높이며), 8 mm 당기기, 놓고 물러나기

판 하나는 탑 하나에서 시도 `TRIES`번이다. 뺀 블록은 치우고, 그만두거나 놓은 블록은 삐져나온 채 남는다: 다음 시도는 그 탑에서 한다.
다른 블록이 하나라도 떨어지면 판이 끝난다 (젠가에서 진 것이다). 뺀 블록을 탑 위에 놓는 것은 아직 없다 (확인 필요).

손댈 블록은 밀어 볼 수 있는 자리 가운데 아무것이나 뽑는다. `--who "tap|<값 망>"`이면 톡 쳐 보고 고른다 (사용자가 두는 법: 톡 치고
이웃을 본다): 블록마다 닿은 뒤 `TAP_MM`걸음만 밀어 보고 물러나고, 값 망이 그 자리에서 더 밀어 갈 값을 가장 높게 매긴 블록부터 시도한다.
톡은 시도로 세지 않는다 (확인 필요: 목표 시험의 "다섯 번 시도"에 톡을 넣을지는 사용자가 정한다).

팔의 틀림은 지어내지 않고 12-23 실물 기록에서 뽑은 것(`arm_traces.json`)을 다시 쓴다: 밀기는 걸음마다 보낸 자리와 간 자리의 차와
옆·위로 흐른 양, 당기기는 손끝이 곧은 길에서 벗어난 양이다. 손 높이의 틀림, 무는 자리, 무는 폭은 재지 않은 값이라 넓게 흩는다
(확인 필요).

적는 것은 참값이다 (걸음마다 블록 39개의 자세와 도구·손의 자세까지: 손목 카메라 그림을 그릴 때 쓴다). 정책이 보는 읽기의 잡음은
배우는 쪽에서 섞는다. 손짓을 고르는 쪽은 `Chooser`이고, 처음에는 폭을 넓게 흩은 버릇(`Habit`)들이 고른다.

    python extract.py traces <길 파일> --out arm_traces.json      # 실물 기록에서 팔의 틀림을 뽑는다
    python extract.py run --seeds 10 --jobs 10 --out <폴더>
    python extract.py show <폴더>
"""

import argparse
import copy
import ctypes
import json
import sys
import time
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import relive as rl
import senses as sn
import tower_world as tw
from numpy.typing import NDArray
from pull_cells import Following
from tower_world import F, Slot

HERE = Path(__file__).parent
ORDER: list[Slot] = sn.ORDER
"""자세를 적는 차례 (39칸). 치운 블록의 칸은 0이다"""

PUSH1, PUSH4, GRIP, LEAVE, PULL, PULL_DOWN, PULL_UP, PULL_FAR, RELEASE = range(9)
ACTIONS = (
    "1 mm 밀기",
    "4 mm 밀기",
    "물기",
    "그만두기",
    "당기기",
    "낮추며 당기기",
    "높이며 당기기",
    "멀리 당기기",
    "놓기",
)
PUSHING, PULLING, LOOKING = sn.PUSHING, sn.PULLING, sn.LOOKING

TRIES = 3
LAYERS = (5, 12)
"""미는 층: 4층 아래는 팔이 못 가고 맨 위층은 밀지 않는다 (rollout.py와 같다)"""
START_MM = sn.START_MM
"""도구는 믿는 끝면의 이만큼 앞에서 떠난다 (갈래 007의 `CLOSE_MM`)"""
SENT_MOST_MM = 43.0
"""밀기로 보내는 가장 먼 자리: 믿는 끝면에서 40 mm 깊이"""
GRIP_FROM_MM = 16.0
"""블록이 이만큼 넘게 나와야 문다: 손가락(끝에서 9.5 mm에 폭 13 mm)이 탑 밖에 있을 자리"""
PUSH_SPEED, PULL_SPEED = 0.003, 0.007
"""밀기는 갈래 007의 걸음, 당기기는 12-23 실물 당기기 셋의 빠르기 (6.6 ~ 7.2 mm/s)"""
PULL_MM, FAR_MM, NUDGE_MM = 3.0, 8.0, 0.5
NUDGE_MOST_MM = 2.0
"""당기며 낮추거나 높인 양의 합은 이 안에 둔다: 12-23 실물에서 손이 뜬 양이 0.3 ~ 2.6 mm였다"""
FREE_MM = 70.0
"""블록이 처음 자리에서 이만큼 나가면 다 나온 것이다 (길이 75 mm). 거기서 든 채 더 빼고 들어 올린다"""
AWAY_MM = (75.0, 30.0)
"""다 뺀 블록을 든 채 더 물러나는 양과 그 뒤에 오르는 양. 12-27 실물 판의 팔은 블록 뒤끝이 탑 면에서 10 mm 나온 데서 60 mm를 더 곧게 물러난
뒤에 올랐다 (돌림판을 돌리려고 비킨 것이다). 12-27까지는 20 mm였다: 위층에서 나와 있는 블록을 뒤끝이 들어 올려 탑이 무너졌고, 실물에는 없는
일이었다"""
AWAY_SPEED = 0.02
BITE_MM, PAST_MM, TOWARD_DEG, OPEN_MM = 9.5, 3.0, 10.0, 30.0
"""손이 무는 자리 (chain.py와 같다: 12-23 실물 손끝 자세)"""
CLOSE_SPEED = 0.0044
"""손가락 사이가 좁아지는 빠르기 [m/s]: 실물은 30 mm에서 16 ~ 17 mm까지 3.0 ~ 3.5초"""
WIDTH_MM = (16.0, 17.2)
"""다 오므린 폭: 실물 셋은 16.03, 16.18, 17.14"""
HAND_K = tw.Hand(
    R=np.eye(3),
    at=np.zeros(3),
    k_move=(4170.0, 5000.0, 2000.0),
    k_turn=(3.07, 27.8, 30.0),
    pivot=0.123,
)
"""무는 자세에서 손끝의 무름 (도구의 위아래, 당기는 쪽, 다가가는 쪽 [N/m]과 그 축 둘레 [N·m/rad]): 관절마다 잰 무름(horibot 보정, 12-04 실물 사진
284장)을 실물 물기 다섯의 자세에서 손끝으로 옮긴 것이다. 당기는 쪽이 약 200 N/m로 가장 무르다: 1 N이면 5 mm 덜 간다"""
STIFF = (0.7, 1.4)
"""그 단단함에 시도마다 곱하는 몫의 두 끝"""
CLOSE_DEG = 1.5
"""실물 판 프로그램은 손의 기울기가 이 안으로 맞게 읽히면 오므린다 (갈래 007 `tower_grip.CLOSE_DEG`)"""
ROLL_OFF_DEG, ROLL_READ_DEG = 2.0, 0.7
"""무는 자리에 처음 섰을 때 손이 블록에 견줘 기운 양의 흩어짐 (실물 판에서 읽은 것 -1.7, -0.7)과, 옆면에서 읽는 기울기의 치우침 (`settled_roll`을
맞춘 세 블록의 남은 틀림) [°]"""
PINCH_SPREAD = 0.3
"""약하게 무는 힘의 흩어짐 (로그의 표준편차, 실물에서 재기 전의 가정). 실물 서보는 목표 폭을 못 따라간 양으로만 힘을 안다: 부하 한 눈금(0.8 %)이
0.7 N쯤이고, 톱니의 마찰(2 ~ 4 %)이 닫힐 때 얹힌다 (12-27 두 판의 그리퍼 기록)"""
TILT_READ_DEG = (0.2, 0.2)
"""오므린 뒤 블록이 돈 각을 읽는 틀림: 물기마다의 치우침과 읽을 때마다의 흩어짐 [°]. 12-27 run5b에서 두 길로 읽은 값이 0.3° 달랐다 (옆 블록에
견준 것 -0.86, 손 안에서 읽은 것에 팔의 숨은 움직임을 더한 것 -1.17)"""
LOST_MM = 12.0
"""손이 간 만큼 블록이 못 따라와 이만큼 벌어지면 놓친 것이다"""
MOST_DECISIONS = 80
TAP_MM = sn.TAP_MM
"""톡: 닿은 뒤 1 mm씩 이만큼 더 밀어 보고 물러난다. 블록이 제자리(3 mm 안)에 남아야 뒤에 그 블록을 고를 수 있다"""
TAP_MOST = 9
"""톡 한 번의 가장 많은 걸음: 믿는 끝면의 틀림(틈 0.5 ~ 6 mm)을 지나 닿고 두 걸음"""
TAPPED_IN_M = 0.008
"""톡 쳐 본 블록은 제자리에서 이만큼 밀려 있어도 고를 수 있다 (헐거운 블록은 톡에 2 ~ 4 mm 간다)"""
SETTLE_LEAST_S, SETTLE_MOST_S, QUIET = 0.1, 0.6, 1e-3
"""걸음 뒤에 서기를 기다리는 시간과, 섰다고 보는 빠르기 [m/s, rad/s]. 실물은 걸음 사이가 2 ~ 3초다"""
MOVING_MM_S = 10.0
REST_S = 0.5
TURN_REST_S = 0.5
"""돌림판이 선 뒤 기다리는 시간 [s]"""
AXIS_OFF_MM = 2.0
"""돌림판 축이 탑 가운데에서 벗어난 양의 흩어짐 [mm] (확인 필요: 재지 않았다. 탑은 판의 기준 벽 둘에 대고 쌓는다)"""
CLEAN_MM = 5.0
"""빼냈을 때 다른 블록이 이보다 덜 움직였으면 깨끗이 빼낸 것이다 (push_env.py와 같다)"""
WORLD_MIX: tuple[tuple[str, float], ...] = (
    ("ends-grip", 0.30),
    ("slope", 0.25),
    ("wedge", 0.20),
    ("shape", 0.10),
    ("grip", 0.05),
    ("ends-grip-deep", 0.10),
)
"""탑 세계를 섞는 몫 (`relive.WORLDS`). 어느 것이 실물인지 모른다: 재지 않은 것을 하나로 정하지 않고 다 겪게 한다"""

COLS = (
    "phase",
    "action",
    "mask",
    "sent",
    "went",
    "flex",
    "tool_side",
    "tool_lift",
    "block",
    "end_up",
    "tilt",
    "above",
    "over",
    "beside",
    "below",
    "most",
    "moved5",
    "down",
    "width",
    "hand_up",
    "slip",
    "nudge",
    "speed",
)
"""걸음마다 적는 참값. sent는 보낸 양(밀기는 떠난 자리에서, 당기기는 문 자리에서) [mm], went는 밑동이 실제로 간 양, block은 블록이
시도를 시작한 자리에서 미는 쪽으로 간 양, end_up은 나오는 끝이 들린 양, above는 위층들 가운데 가장 많이 간 층의 가운데 값, over는
위 블록 전체의 가운데 값, beside는 같은 층에서 가장 많이 간 블록, below는 바로 아래층의 가운데 값, most는 다른 블록 가운데 가장 많이
움직인 거리, moved5는 5 mm 넘게 움직인 블록 수, down은 떨어진 블록 수, slip은 문 뒤로 손이 간 양 − 블록이 간 양, nudge는 당기며
낮추거나 높인 양의 합, speed는 걸음 뒤에 가장 빠른 다른 블록 [mm/s]"""


# ---- 실물 팔의 틀림 ----


@dataclass(frozen=True)
class Traces:
    """12-23 실물 기록에서 뽑은 팔의 틀림 [mm]. push는 밀기마다 걸음 차례의 (간 양 − 보낸 양, 옆, 위), pull은 당기기마다 당긴
    거리 1 mm마다의 (옆, 위)다. 모두 그 토막의 처음에 견준 값이다."""

    push: list[dict[str, list[float]]]
    pull: list[dict[str, list[float]]]
    turn: list[dict[str, Any]]
    """12-23 밤 실물 돌림판(13층 탑을 얹음)이 90° 돌 때 서보가 읽은 각의 흐름 (`turn_traces.json`: dt_s마다 deg)"""

    @staticmethod
    def load(path: Path = HERE / "arm_traces.json") -> "Traces":
        book = json.loads(path.read_text(encoding="utf-8"))
        turn = json.loads(path.with_name("turn_traces.json").read_text(encoding="utf-8"))["turns"]
        return Traces(book["push"], book["pull"], turn)


class Arm:
    """이 시도에서 팔이 보낸 자리에서 벗어나는 양. 실물 기록의 토막을 골라 크기를 흩고 옆·위는 방향도 뒤집어 쓴다."""

    def __init__(self, rng: np.random.Generator, traces: Traces) -> None:
        self._push: dict[str, tuple[F, int]] = {}
        for key in ("err", "side", "up"):
            src = np.asarray(traces.push[int(rng.integers(len(traces.push)))][key])
            scale = float(rng.uniform(0.6, 1.4))
            if key != "err":
                scale *= float(rng.choice((-1.0, 1.0)))
            self._push[key] = (src * scale, int(rng.integers(len(src))))
        self._pull: dict[str, F] = {}
        for key in ("side", "up"):
            src = np.asarray(traces.pull[int(rng.integers(len(traces.pull)))][key])
            scale = float(rng.uniform(0.3, 1.3))
            if key == "side":
                scale *= float(rng.choice((-1.0, 1.0)))
            self._pull[key] = src * scale

    def push(self, k: int) -> tuple[float, float, float]:
        """밀기의 k째 걸음에서 (미는 쪽, 옆, 위)로 벗어난 양 [mm]. 토막이 끝나면 되짚어 간다."""
        out = []
        for key in ("err", "side", "up"):
            src, first = self._push[key]
            span = max(1, 2 * (len(src) - 1))

            def at(i: int, src: F = src, span: int = span) -> float:
                j = i % span
                return float(src[j if j < len(src) else span - j])

            out.append(at(first + k) - at(first))
        return out[0], out[1], out[2]

    def pull(self, mm: float) -> tuple[float, float]:
        """문 자리에서 mm만큼 당겼을 때 (옆, 위)로 벗어난 양 [mm]. 토막을 넘으면 마지막 값에 머문다."""
        side, up = self._pull["side"], self._pull["up"]
        return (
            float(np.interp(mm, np.arange(len(side)), side)),
            float(np.interp(mm, np.arange(len(up)), up)),
        )


# ---- 시도 하나 ----


def carry(t: tw.Tower, w: tw.World) -> None:
    """물리의 블록 자세를 탑에 옮긴다: 다음 단계가 여기서 시작한다 (chain.py와 같다)."""
    for s, T in w.snapshot().items():
        t.poses[s] = T


def take(t: tw.Tower, slot: Slot) -> None:
    """빼낸 블록을 탑에서 치운다."""
    for book in (t.poses, t.thick, t.top, t.ends):
        book.pop(slot, None)


def flat(v: F) -> F:
    out = np.array([v[0], v[1], 0.0])
    return out / float(np.linalg.norm(out))


def roll_of(rng: np.random.Generator) -> dict[str, float]:
    """무는 일에 숨은 값 셋: 손이 처음 기운 양과 읽기의 치우침 [°], 약하게 물 때 (`Attempt.pinch`) 시킨 힘에 곱해지는 몫."""
    return {
        "roll_off": float(rng.normal(0.0, ROLL_OFF_DEG)),
        "roll_bias": float(rng.normal(0.0, ROLL_READ_DEG)),
        "pinch": float(np.exp(rng.normal(0.0, PINCH_SPREAD))),
    }


def high_of(rng: np.random.Generator) -> float:
    """옆면을 읽어 맞춘 뒤에 남는 손 높이의 틀림 [mm]. 열에 하나쯤은 잘못 읽어 크게 틀린다."""
    return float(rng.normal(0.0, 0.35) if rng.random() < 0.85 else rng.uniform(-1, 2.6))


def bite_of(rng: np.random.Generator) -> dict[str, float]:
    """같은 블록을 다시 물 때 새로 정해지는 숨은 값들. 어느 쪽에서 무는지와 손의 무름은 그대로다."""
    return {
        "high_mm": high_of(rng),
        "width_mm": float(rng.uniform(*WIDTH_MM)),
        "bite_mm": float(BITE_MM + rng.normal(0.0, 1.0)),
        "past_mm": float(PAST_MM + rng.normal(0.0, 1.0)),
        "toward_deg": float(TOWARD_DEG + rng.normal(0.0, 2.0)),
        **roll_of(rng),
    }


def squared(off: float, bias: float, close: float, aim: float = 0.0) -> float:
    """옆면을 읽어 손을 맞춘 뒤 남는 차 [°]. 손은 처음에 off만큼 기울어 있고(+면 나온 끝을 들려고 한다) 읽기는 bias만큼 치우친다. 읽은 차가 close
    안이면 그대로 오므리고, 아니면 읽은 만큼 돌려 aim에 맞춘다."""
    return off if abs(off + bias - aim) <= close else aim - bias


class Attempt:
    """탑 t에서 slot 블록을 sign 쪽으로 밀어 빼는 시도 하나. `step`으로 손짓을 하나씩 한다."""

    by_program = False
    """실물 판 프로그램의 법(`Program`)으로 당겼다: 손짓의 뜻이 손짓 표와 다르다"""
    close_deg, aim_deg = CLOSE_DEG, 0.0
    """손의 기울기를 맞출 때 그대로 오므리는 문턱과, 맞추려는 기울기 (+면 나온 끝을 들려고 한다)"""
    pinch: float | None = None
    """이 힘 [N]으로 문다. 없으면 기록의 폭까지 오므린다 (실물 판이 무는 힘: 실물의 폭 셋과 한 쌍의 단단함 6 N/mm에서 6 ~ 13 N)"""
    bites = 1
    """이 블록을 몇 번째 문 것인가 (`once_more`)"""

    def __init__(
        self,
        t: tw.Tower,
        slot: Slot,
        sign: float,
        rng: np.random.Generator,
        world: str,
        traces: Traces,
        axis: tuple[float, float] = (0.0, 0.0),
        known: Mapping[str, float] | None = None,
    ) -> None:
        """known은 실물에서 잰 숨은 값이다 (`twin_again.py`: 도구가 닿은 자리). 뽑은 값을 덮는다: 뽑는 차례는 그대로라 나머지 값은 같다."""
        self.t, self.slot, self.rng, self.world = t, slot, rng, world
        self.traces, self.table = traces, tw.Table(axis=axis)
        """탑은 돌림판 위에 선다. 팔은 한쪽에서만 일하고, 민 뒤에 판을 돌려 블록이 나온 쪽을 팔 앞으로 가져온다"""
        _, self.contact_s, below = rl.WORLDS[world]
        self.layer = slot[0]
        self.frozen = [s for s in t.poses if s[0] < self.layer - below]
        self.arm = Arm(rng, traces)
        self.up = np.array([0.0, 0.0, 1.0])
        a = np.array([1.0, 0.0, 0.0]) if self.layer % 2 else np.array([0.0, 1.0, 0.0])
        T = t.poses[slot]
        self.u = sign * flat(T[:3, 0] * np.sign(T[:3, 0] @ a))
        """미는 쪽 = 블록이 나오는 쪽 (블록의 길이 축)"""
        # 재지 않은 값들 (확인 필요): 믿는 끝면의 틀림, 도구가 옆·위로 비낀 양, 틀어진 각
        self.hidden: dict[str, float] = {
            "gap_mm": float(np.clip(START_MM + rng.normal(0.0, 1.0), 0.5, 6.0)),
            "off_side_mm": float(rng.normal(0.0, 1.0)),
            "off_up_mm": float(rng.normal(0.0, 0.4)),
            "twist_deg": float(rng.normal(0.0, 1.0) if rng.random() < 0.6 else rng.uniform(-8, 8)),
            "high_mm": high_of(rng),
            "width_mm": float(rng.uniform(*WIDTH_MM)),
            "side": float(rng.choice((-1.0, 1.0))),
            "bite_mm": float(BITE_MM + rng.normal(0.0, 1.0)),
            "past_mm": float(PAST_MM + rng.normal(0.0, 1.0)),
            "toward_deg": float(TOWARD_DEG + rng.normal(0.0, 2.0)),
            "palm": float(np.exp(rng.uniform(0.0, np.log(3.75)))),
            **roll_of(rng.spawn(1)[0]),
        }
        self.hidden.update(known or {})
        h = self.hidden
        self.axis = tw.rotz(np.radians(h["twist_deg"])) @ self.u
        left = np.cross(self.up, self.axis)
        face = T[:3, 3] - self.u * tw.LENGTH / 2
        face = face + (left * h["off_side_mm"] + self.up * h["off_up_mm"]) * 1e-3
        self.w = tw.World(
            t,
            frozen=self.frozen,
            tool=tw.Tool(
                face=face,
                axis=self.axis,
                gap=h["gap_mm"] * 1e-3,
                side_k=rl.ARMS["side"][1],
                damping=rl.ARMS["side"][2],
            ),
            contact_s=self.contact_s,
        )
        self.home = self.w.where.copy()
        before = {s: t.poses[s].copy() for s in self.w.free}
        self.w.run(rl.SETTLE_S)
        self.start = self.w.snapshot()
        weight = tw.MASS * tw.G * max(1, sum(1 for s in t.poses if s[0] > self.layer))
        self.share = self.w.load_on(slot) / weight
        """위 탑의 무게 가운데 이 블록이 지는 몫 (참값: 정책은 모른다)"""
        self.phase, self.k, self.sent, self.went = PUSHING, 0, 0.0, 0.0
        self.look_first = _LOOK[0]
        """물기 전에 판을 90° 돌려 옆에서 보는가 (`run --straight`이면 거짓: 실물 판 프로그램처럼 보지 않고 바로 문다)"""
        self.pushes = 0
        self.nudge, self.grip_at, self.out, self.grip_side = 0.0, np.zeros(3), self.u, np.zeros(3)
        self.at_grip: dict[str, float] = {}
        self.over_at_grip, self.clear, self.approach = 0.0, 0.0, np.zeros(3)
        self.blocked: list[list[int]] = []
        self.block_down, self.unstable = False, False
        self.done, self.result = False, ""
        self.rows: list[list[float]] = []
        seed = int(rng.integers(2**62))
        self.senses = sn.Senses(
            np.random.default_rng(seed),
            eyes=_EYES[0],
            ends=sn.Ends(
                np.random.default_rng([seed, 1]), ORDER, [s in t.poses for s in ORDER], self.layer
            )
            if _ENDS[0]
            else None,
            blind=_BLIND_NOW[0],
        )
        self.reads: list[F] = []
        """걸음마다 로봇이 읽은 숫자 (`senses.READ`): 참값에 실물만큼의 잡음을 섞은 것이다"""
        self.poses: list[NDArray[np.float32]] = []
        self.hands: list[NDArray[np.float32]] = []
        self.speed = 0.0
        self.quarters, self.turned = 0, 0.0
        """돌림판을 90°씩 돌린 횟수와 돈 각의 합 [도]"""
        self.turn_pick = [int(rng.integers(len(traces.turn))) for _ in range(2)]
        self._note(-1)
        if tw.fallen(before, self.start):
            # 밀기도 전에 블록이 떨어졌다: 앞 시도가 남긴 탑이 서 있지 못한 것이다
            self.unstable = True
            self._finish("fell")

    # ---- 고를 수 있는 손짓 ----

    def mask(self) -> NDArray[np.bool_]:
        m = np.zeros(len(ACTIONS), dtype=np.bool_)
        if self.done:
            return m
        if self.phase == PUSHING:
            m[PUSH1] = self.sent + 1.0 <= SENT_MOST_MM
            m[PUSH4] = self.sent + 4.0 <= SENT_MOST_MM
            m[GRIP] = self.value("block") >= GRIP_FROM_MM
            m[LEAVE] = True
        elif self.phase == LOOKING:
            m[[GRIP, LEAVE]] = True
        else:
            m[[PULL, PULL_FAR, RELEASE]] = True
            m[PULL_DOWN] = self.nudge - NUDGE_MM >= -NUDGE_MOST_MM
            m[PULL_UP] = self.nudge + NUDGE_MM <= NUDGE_MOST_MM
        return m

    def value(self, col: str) -> float:
        return self.rows[-1][COLS.index(col)]

    # ---- 손짓 ----

    def step(self, action: int) -> None:
        assert not self.done and self.mask()[action], (action, self.phase)
        self.k += 1
        if action in (PUSH1, PUSH4):
            self._push(1.0 if action == PUSH1 else 4.0)
        elif action == GRIP:
            self._take()
        elif action == LEAVE:
            self.w.run(REST_S)
            self._finish("left")
        elif action == RELEASE:
            self._release()
        else:
            dz = {PULL: 0.0, PULL_FAR: 0.0, PULL_DOWN: -NUDGE_MM, PULL_UP: NUDGE_MM}[action]
            self._pull(FAR_MM if action == PULL_FAR else PULL_MM, dz)
        self.after(action)

    def after(self, action: int) -> None:
        """손짓 하나를 한 뒤: 적고, 시도가 끝났는지 본다."""
        if not np.isfinite(self.w.data.qpos).all():
            self.done, self.result = True, "broken"
            return
        self._note(action)
        if self.done:
            return
        if self.value("down") > 0:
            self._finish("fell")
        elif self.phase in (PUSHING, LOOKING) and self._dropped():
            self._finish("dropped")
        elif self.phase == PULLING and self.value("slip") > LOST_MM:
            self._finish("slipped")
        elif self.phase == PULLING and self.value("block") >= FREE_MM:
            self._away(action)
        elif self.k >= MOST_DECISIONS:
            if self.phase == PULLING:
                self.w.close_to(self.clear, 0.01)
                self.w.move_base(self.w.where - self.approach * 0.03, AWAY_SPEED)
            self.w.run(REST_S)
            self._finish("timeout")

    def _settle(self) -> None:
        """설 때까지 기다린다. 다 기다려도 빠른 블록이 있으면 넘어지는 중이라 1초 더 본다."""
        m, d = self.w.model, self.w.data
        least = round(SETTLE_LEAST_S / m.opt.timestep)
        quiet = 0
        for i in range(round(SETTLE_MOST_S / m.opt.timestep)):
            mujoco.mj_step(m, d)
            quiet = quiet + 1 if float(np.abs(d.qvel).max()) < QUIET else 0
            if i >= least and quiet >= 50:
                break
        self.speed = self._moving()
        if self.speed > MOVING_MM_S:
            self.w.run(1.0)

    def _moving(self) -> float:
        """민 블록 말고 가장 빠른 블록의 빠르기 [mm/s] (rollout.py와 같다)."""
        w, worst = self.w, 0.0
        for s, body in w.ids.items():
            if s == self.slot:
                continue
            adr = int(w.model.jnt_dofadr[w.model.body_jntadr[body]])
            v = w.data.qvel[adr : adr + 6]
            worst = max(worst, float(np.linalg.norm(v[:3]) + np.linalg.norm(v[3:]) * tw.LENGTH / 2))
        return worst * 1e3

    def _push(self, mm: float) -> None:
        self.sent += mm
        self.pushes += 1
        err, side, up = self.arm.push(self.pushes)
        self.went = self.sent + err
        left = np.cross(self.up, self.axis)
        to = self.home + (self.axis * self.went + left * side + self.up * up) * 1e-3
        self.w.move_base(to, PUSH_SPEED)
        self._settle()

    def _dropped(self) -> bool:
        """민 블록이 탑에서 빠져 떨어졌나."""
        return bool(
            tw.fallen({self.slot: self.start[self.slot]}, {self.slot: self.w.at(self.slot)})
        )

    def _turn(self) -> None:
        """돌림판을 90° 돌린다: 실물에서 잰 각의 흐름대로, 도구와 손은 치운 채. 탑은 판의 마찰로만 따라 돈다.

        팔은 제자리에 있고 탑이 돈다. 적는 틀은 탑과 같이 돌려, 블록 자세를 처음 틀(미는 쪽이 u)로 되돌려 둔다.
        """
        w = tw.World(self.t, frozen=self.frozen, table=self.table, contact_s=self.contact_s)
        w.hold(0.1)
        trace = self.traces.turn[self.turn_pick[self.quarters % len(self.turn_pick)]]
        deg = w.turn(trace["deg"], float(trace["dt_s"]))
        w.hold(TURN_REST_S)
        a = np.radians(-deg)
        back = np.eye(4)
        back[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        centre = np.array([*self.table.axis, 0.0])
        back[:3, 3] = centre - back[:3, :3] @ centre
        for s, T in w.snapshot().items():
            self.t.poses[s] = back @ T
        self.quarters += 1
        self.turned += abs(deg)
        self.w = tw.World(self.t, frozen=self.frozen, contact_s=self.contact_s)

    def _take(self) -> None:
        """물기를 고른 자리: 밀다가 고르면 판을 90° 돌려 옆에서 보고, 본 뒤에 또 고르면 마저 돌려 문다. 옆에서 보지 않는 판
        (`look_first`가 거짓)은 같은 양을 돌려 바로 문다: 옆에서 본 읽기가 없이 당기기로 간다."""
        if self.phase == PUSHING:
            self._look()
            if self.look_first:
                return
        self._grip()

    def park(self) -> None:
        """물기를 고른 자리에서 멈춘다: 도구를 물리고 탑을 넘긴다. 다른 블록을 민 뒤에 `resume`으로 이어서 문다."""
        self.w.run(REST_S)
        carry(self.t, self.w)
        self.parked = self.w.snapshot()

    def resume(self, world: Callable[..., tw.World] = tw.World) -> None:
        """다른 시도가 지나간 탑에서 잇는다. 그동안 다른 블록이 옮겨진 만큼은 처음 자리도 같이 옮긴다: 이 블록이 끈 것으로 세지 않는다."""
        self.frozen = [s for s in self.frozen if s in self.t.poses]
        self.w = world(self.t, frozen=self.frozen, contact_s=self.contact_s)
        start = {s: self.start[s].copy() for s in self.w.free}
        for s, T in start.items():
            if s != self.slot:
                T[:3, 3] += self.t.poses[s][:3, 3] - self.parked[s][:3, 3]
        self.start = start

    def _look(self) -> None:
        """도구를 물리고 돌림판을 90° 돌려 옆에서 본다: 미는 쪽이 화면의 가로가 되어 블록과 위아래 층이 간 양이 잘 읽힌다."""
        self.over_at_grip = self.value("over")
        self.w.run(REST_S)
        carry(self.t, self.w)
        self._turn()
        self.phase = LOOKING

    def _grip(self) -> None:
        """판을 90° 더 돌려 블록이 나온 쪽을 팔 앞으로 가져와 손으로 문다."""
        carry(self.t, self.w)
        self._turn()
        self.bite()

    def grasp(self, T: F, roll: float) -> tuple[F, F]:
        """T에 놓인 블록을 무는 손의 방향과 손끝 자리. 실물 판 프로그램처럼 블록이 놓인 높이와 기울기에 맞춰 서되, 높이는 읽기의 틀림만큼, 기울기는
        roll [°]만큼 (+면 나온 끝을 들려고 한다) 어긋나 있다."""
        h = self.hidden
        along = T[:3, 0] * np.sign(T[:3, 0] @ self.u)
        out = flat(along)
        approach = tw.rotz(np.radians(h["side"] * (90.0 + h["toward_deg"]))) @ out
        level = np.column_stack([self.up, np.cross(approach, self.up), approach])
        pitch = np.arcsin(along[2]) + np.radians(roll)
        R = level @ tw.rotz(-h["side"] * pitch)
        at = (
            T[:3, 3]
            + along * (tw.LENGTH / 2 - h["bite_mm"] * 1e-3)
            + approach * h["past_mm"] * 1e-3
            + self.up * (h["high_mm"] - LOW_MM) * 1e-3
        )
        return R, at

    def bite(self) -> None:
        """팔 앞에 온 블록을 손으로 문다. 손이 들어갈 자리에 다른 블록이 있으면 물지 못하고 끝난다."""
        h = self.hidden
        T = self.lay = self.t.poses[self.slot].copy()
        self.out = flat(T[:3, 0] * np.sign(T[:3, 0] @ self.u))
        R, at = self.grasp(T, squared(h["roll_off"], h["roll_bias"], self.close_deg, self.aim_deg))
        approach = R[:, 2]
        # 손가락이 블록에 닿지 않을 만큼 벌려 놓는다: 손이 높으면 아래 손가락이 먼저 닿아 블록을 민다 (chain.py와 같다)
        clear = self.t.thick.get(self.slot, tw.THICK) + (2 * abs(h["high_mm"]) + 1.5) * 1e-3
        self.clear = min(clear, OPEN_MM * 1e-3)
        share = np.log(h["palm"]) / np.log(3.75)  # 0 ~ 1에서 고르다
        stiff = float(STIFF[0] * (STIFF[1] / STIFF[0]) ** share)
        (mx, my, mz), (tx, ty, tz) = HAND_K.k_move, HAND_K.k_turn
        self.w = tw.World(
            self.t,
            frozen=self.frozen,
            hand=tw.Hand(
                R=R,
                at=at,
                opening=self.clear,
                k_move=(mx * stiff, my * stiff, mz * stiff),
                k_turn=(tx * stiff, ty * stiff, tz * stiff),
                pivot=HAND_K.pivot,
            ),
            contact_s=self.contact_s,
        )
        self.phase = PULLING
        self.grip_at, self.grip_side = at, np.cross(self.up, self.out)
        self.sent, self.went, self.nudge = 0.0, 0.0, 0.0
        self.approach = approach
        hit = self.w.hand_hits()
        if hit:
            self.blocked = [list(s) for s in hit]
            self._finish("no-room")
            return
        self.w.run(0.3)
        before = self._ends()
        if self.pinch is None:
            self.w.close_to(h["width_mm"] * 1e-3, CLOSE_SPEED)
        else:
            self.w.close_on(self.pinch * h["pinch"], CLOSE_SPEED, h["width_mm"] * 1e-3)
        self._settle()
        after = self._ends()
        self.at_grip = {
            "block": float((self.w.at(self.slot)[:3, 3] - self.start[self.slot][:3, 3]) @ self.u)
            * 1e3,
            "lift": (after - before) * 1e3,
        }

    def once_more(self, rng: np.random.Generator) -> "Attempt":
        """당기다 놓은 블록을 그 탑 그대로에서 다시 문 시도: 손이 블록에 맞은 정도와 팔이 벗어나는 길만 새로 뽑는다 (`bite_of`). 본 것은 밀던
        때까지만 이어진다."""
        assert self.result == "let-go"
        new = copy.copy(self)
        n = 1 + max(i for i, row in enumerate(self.rows) if row[COLS.index("phase")] == PUSHING)
        new.rows, new.reads = self.rows[:n], self.reads[:n]
        new.poses, new.hands = self.poses[:n], self.hands[:n]
        new.rng, new.arm = rng, Arm(rng, self.traces)
        new.hidden = self.hidden | bite_of(rng)
        new.senses = copy.deepcopy(self.senses)
        new.at_grip, new.blocked = {}, []
        new.k, new.bites = new.pushes + 1, self.bites + 1
        new.done, new.result = False, ""
        new.bite()
        new.after(GRIP)
        return new

    def _ends(self) -> float:
        """블록의 나오는 끝 가운데의 높이 [m]."""
        T = self.w.at(self.slot)
        return float((T[:3, 3] + T[:3, 0] * np.sign(T[:3, 0] @ self.u) * tw.LENGTH / 2)[2])

    def _pull(self, mm: float, dz: float) -> None:
        self.sent += mm
        self.nudge += dz
        side, up = self.arm.pull(self.sent)
        self.went = self.sent
        to = (
            self.grip_at
            + (self.out * self.sent + self.grip_side * side + self.up * (up + self.nudge)) * 1e-3
        )
        self.w.move_base(to, PULL_SPEED)
        self._settle()

    @property
    def pitch(self) -> float:
        """문 블록의 나온 끝이 물기 전보다 들린 각 [°] (숙었으면 음수)."""
        ends = [M[2, 0] * np.sign(M[:3, 0] @ self.u) for M in (self.w.at(self.slot), self.lay)]
        return float(np.degrees(np.arcsin(ends[0]) - np.arcsin(ends[1])))

    def roll(self, deg: float) -> None:
        """손을 다가가는 축 둘레로 돌려 문 블록의 나온 끝을 deg [°]만큼 든다 (음수면 숙인다)."""
        self.w.tilt_hand(-self.hidden["side"] * deg)
        self._settle()

    def _release(self) -> None:
        self.w.close_to(self.clear, 0.01)
        self.w.move_base(self.w.where - self.approach * 0.03, AWAY_SPEED)
        self.w.run(REST_S)
        self._finish("let-go")

    def _away(self, action: int) -> None:
        """다 나온 블록을 든 채 더 빼고 들어 올린다: 얹혀 나온 블록은 여기서 떨어진다."""
        self.w.move_base(self.w.where + self.out * AWAY_MM[0] * 1e-3, AWAY_SPEED)
        self.w.move_base(self.w.where + self.up * AWAY_MM[1] * 1e-3, AWAY_SPEED)
        self.w.run(REST_S)
        now = self.w.snapshot()
        down = len(tw.fallen(self.start, now, self.slot))
        held = float(np.linalg.norm(now[self.slot][:3, 3] - self.w.data.body("palm").xpos)) < 0.06
        # 마지막 줄을 다 물러난 뒤의 것으로 바꿔 적는다
        self.rows.pop()
        self.reads.pop()
        self.poses.pop()
        self.hands.pop()
        self._note(action)
        self._finish("fell" if down else ("out" if held else "slipped"))

    # ---- 적기 ----

    def _note(self, action: int) -> None:
        w, slot, u = self.w, self.slot, self.u
        now = w.snapshot()
        gone = {s: float((now[s][:3, 3] - self.start[s][:3, 3]) @ u) * 1e3 for s in w.free}
        others = [s for s in w.free if s != slot]
        shift = [float(np.linalg.norm(now[s][:3, 3] - self.start[s][:3, 3])) * 1e3 for s in others]

        def middle(layer: int) -> float | None:
            v = [gone[s] for s in others if s[0] == layer]
            return float(np.median(v)) if v else None

        ups = [m for m in (middle(n) for n in range(self.layer + 1, 14)) if m is not None]
        over = [gone[s] for s in others if s[0] > self.layer]
        beside = [gone[s] for s in others if s[0] == self.layer]
        T, T0 = now[slot], self.start[slot]
        lead = np.sign(T0[:3, 0] @ u)
        end_up = float(
            (T[:3, 3] + T[:3, 0] * lead * tw.LENGTH / 2)[2]
            - (T0[:3, 3] + T0[:3, 0] * lead * tw.LENGTH / 2)[2]
        )
        row: dict[str, float] = {c: 0.0 for c in COLS}
        row.update(
            phase=float(self.phase),
            action=float(action),
            sent=self.sent,
            went=self.went,
            block=gone[slot],
            end_up=end_up * 1e3,
            tilt=float(np.degrees(np.arccos(np.clip(T[:3, 2] @ T0[:3, 2], -1.0, 1.0)))),
            above=max(ups, default=0.0),
            over=float(np.median(over)) if over else 0.0,
            beside=max(beside, default=0.0),
            below=middle(self.layer - 1) or 0.0,
            most=max(shift, default=0.0),
            moved5=float(sum(v > 5.0 for v in shift)),
            down=float(len(tw.fallen(self.start, now, slot))),
            nudge=self.nudge,
            speed=self.speed,
        )
        if w.tool is not None:
            row.update(
                flex=w.flex * 1e3, tool_side=w.bend("side") * 1e3, tool_lift=w.bend("lift") * 1e3
            )
            body = "tip"
        elif w.hand is None:
            body = ""
        else:
            q = [float(w.data.joint(n).qpos[0]) for n in ("up", "down")]
            hand_gone = float((w.data.body("palm").xpos - self.grip_at) @ self.out) * 1e3
            row.update(
                width=(w.hand.opening + q[0] - q[1]) * 1e3,
                hand_up=w.bend("move/x") * 1e3,
                slip=hand_gone - (gone[slot] - self.at_grip.get("block", gone[slot])),
            )
            body = "palm"
        self.rows.append([row[c] for c in COLS])
        self.rows[-1][COLS.index("mask")] = float(
            sum(1 << i for i, ok in enumerate(self.mask()) if ok)
        )
        seen = None
        if self.senses.ends is not None:
            # 끝면 층만 읽는 눈에는 블록마다 간 양을 준다 (얼려 둔 아래층은 0, 탑에 없는 블록은 nan)
            seen = np.array([[gone.get(b, 0.0) if b in self.t.poses else np.nan for b in ORDER]])
        self.reads.append(self.senses.read(np.asarray(self.rows[-1]), COLS, seen)[0])
        pose = np.zeros((len(ORDER), 7), np.float32)
        for i, s in enumerate(ORDER):
            if s in now:
                pose[i, :3], pose[i, 3:] = now[s][:3, 3], tw.quat(now[s][:3, :3])
            elif s in self.t.poses:
                pose[i, :3], pose[i, 3:] = (
                    self.t.poses[s][:3, 3],
                    tw.quat(self.t.poses[s][:3, :3]),
                )
        self.poses.append(pose)
        if body:
            b = w.data.body(body)
            self.hands.append(np.concatenate([b.xpos, b.xquat]).astype(np.float32))
        else:
            self.hands.append(np.zeros(7, np.float32))

    def _finish(self, result: str) -> None:
        if self.done:
            return
        self.done, self.result = True, result
        carry(self.t, self.w)
        self.block_down = self._dropped()
        if result == "out" or self.block_down:
            take(self.t, self.slot)

    def pack(self) -> dict[str, Any]:
        rows = np.asarray(self.rows, dtype=np.float32)
        col = COLS.index
        rows[-1, col("mask")] = 0.0
        return {
            "rows": rows,
            "reads": np.asarray(self.reads, dtype=np.float32),
            "poses": np.stack(self.poses),
            "hands": np.stack(self.hands),
            "meta": {
                "world": self.world,
                "layer": self.layer,
                "place": self.slot[1],
                "u": [round(float(v), 5) for v in self.u],
                "share": round(float(self.share), 4),
                "result": self.result,
                "decisions": len(self.rows) - 1,
                "pushes": self.pushes,
                "block_mm": round(float(rows[-1, col("block")]), 2),
                "over_mm": round(float(rows[-1, col("over")]), 2),
                "most_mm": round(float(rows[-1, col("most")]), 2),
                "down": int(rows[-1, col("down")]),
                "block_down": bool(self.block_down),
                "blocked": self.blocked,
                "unstable": self.unstable,
                "grip": {k: round(v, 3) for k, v in self.at_grip.items()},
                "hidden": {k: round(v, 3) for k, v in self.hidden.items()},
                "friction": round(self.t.friction, 4),
                "extra": {k: round(float(v), 4) for k, v in self.t.extra.items()},
                "frozen": len(self.frozen),
                "quarters": self.quarters,
                "turned_deg": round(self.turned, 2),
                "straight": not self.look_first,
                "eyes": self.senses.eyes,
                "ends": self.senses.ends is not None,
                "blind": self.senses.blind,
            },
        }


# ---- 손짓을 고르는 쪽 ----

Chooser = Callable[[Attempt, np.random.Generator], int]


@dataclass(frozen=True)
class Habit:
    """손짓을 고르는 버릇 하나. 연습 기록을 넓게 모으려고 시도마다 새로 뽑는다: 어느 버릇이 좋은지는 기록에서 배운다."""

    depth_mm: float
    """블록이 이만큼 나오면 물러 간다"""
    far: float
    """4 mm 걸음을 고르는 몫"""
    flex_stop: float
    """휨이 이만큼 넘으면 그만둔다 [mm] (99면 보지 않는다)"""
    drag_stop: float
    """밀 때 위 블록들이 이만큼 끌려오면 [mm]"""
    drag_then: int
    """그때 하는 일: 0 그대로 밀기, 1 그만두기, 2 바로 물기"""
    pull_far: float
    """8 mm 당기기를 고르는 몫"""
    nudge: float
    """까닭 없이 낮추거나 높이는 몫"""
    react: float
    """당길 때 위 블록이 따라오면 낮추는 몫 (나머지는 그대로 당긴다)"""
    react_up: float
    """그때 낮추지 않고 높이는 몫"""
    follow_stop: float
    """당길 때 위 블록들이 이만큼 따라오면 놓는다 [mm] (99면 놓지 않는다)"""
    eps: float
    """아무 손짓이나 고르는 몫"""
    side_stop: float = 99.0
    """돌려서 옆에서 봤을 때 위 블록들이 이만큼 끌려와 있으면 그만둔다 [mm] (99면 보지 않는다)"""
    go_on: float = 1.0
    """옆에서 본 뒤 마저 돌려 무는 몫 (나머지는 그만둔다)"""

    @staticmethod
    def draw(rng: np.random.Generator) -> "Habit":
        return Habit(
            depth_mm=float(rng.uniform(GRIP_FROM_MM, 40.0)),
            far=float(rng.choice((0.0, 0.2, 0.5, 0.9))),
            flex_stop=float(99.0 if rng.random() < 0.5 else rng.uniform(0.4, 2.5)),
            drag_stop=float(rng.uniform(1.5, 12.0)),
            drag_then=int(rng.choice((0, 1, 2))),
            pull_far=float(rng.choice((0.0, 0.2, 0.6))),
            nudge=float(rng.choice((0.0, 0.1, 0.3))),
            react=float(rng.choice((0.0, 0.5, 1.0))),
            react_up=float(rng.choice((0.0, 0.3))),
            follow_stop=float(99.0 if rng.random() < 0.5 else rng.uniform(2.0, 15.0)),
            eps=float(rng.choice((0.0, 0.05, 0.15))),
            side_stop=float(99.0 if rng.random() < 0.5 else rng.uniform(1.0, 10.0)),
            go_on=float(rng.choice((0.7, 0.9, 1.0))),
        )

    def __call__(self, at: Attempt, rng: np.random.Generator) -> int:
        mask = at.mask()
        if rng.random() < self.eps:
            return int(rng.choice(np.flatnonzero(mask)))
        if at.phase == LOOKING:
            if at.value("over") > self.side_stop:
                return LEAVE
            return GRIP if rng.random() < self.go_on else LEAVE
        if at.phase == PUSHING:
            if at.value("flex") > self.flex_stop:
                return LEAVE
            if at.value("over") > self.drag_stop and self.drag_then:
                return GRIP if self.drag_then == 2 and mask[GRIP] else LEAVE
            if at.value("block") >= self.depth_mm and mask[GRIP]:
                return GRIP
            if not mask[PUSH1]:
                return GRIP if mask[GRIP] else LEAVE
            return PUSH4 if mask[PUSH4] and rng.random() < self.far else PUSH1
        follow = at.value("over") - at.over_at_grip
        if follow > self.follow_stop:
            return RELEASE
        want = PULL_FAR if rng.random() < self.pull_far else PULL
        if follow > 1.0 and rng.random() < self.react:
            want = PULL_UP if rng.random() < self.react_up else PULL_DOWN
        elif rng.random() < self.nudge:
            want = int(rng.choice((PULL_DOWN, PULL_UP)))
        return want if mask[want] else PULL


@dataclass(frozen=True)
class Rule:
    """읽기만 보고 고르는 정해진 규칙: 배운 것과 견줄 바탕이다. careful이 아니면 무슨 일이 있어도 끝까지 간다."""

    careful: bool = True
    depth_mm: float = 30.0
    flex_stop: float = 0.8
    """닿은 뒤 네 걸음의 휨 평균이 이만큼 넘으면 빡빡한 블록이라 그만둔다 [mm]"""
    drag_stop: float = 4.0
    """위층이나 옆 블록이 처음 본 것보다 이만큼 넘게 따라오면 그만둔다 (세 걸음의 가운데 값) [mm]"""
    follow_stop: float = 5.0
    """당길 때 위층이나 옆 블록이 문 뒤로 이만큼 넘게 따라오면 놓는다 [mm]"""

    def __call__(self, at: Attempt, rng: np.random.Generator) -> int:
        mask = at.mask()
        a = np.asarray(at.reads)
        r = sn.READ.index
        push = a[a[:, r("phase")] == PUSHING]

        def mid(part: NDArray[np.float64], col: str, first: bool = False) -> float:
            v = part[:3, r(col)] if first else part[-3:, r(col)]
            v = v[~np.isnan(v)]
            return float(np.median(v)) if len(v) else 0.0

        if at.phase == PUSHING:
            if self.careful and len(push) > 4:
                flex = push[-4:, r("flex")]
                drag = max(
                    mid(push, "above") - mid(push, "above", True),
                    mid(push, "beside") - mid(push, "beside", True),
                )
                if float(flex.mean()) > self.flex_stop or drag > self.drag_stop:
                    return LEAVE
            if mask[GRIP] and (mid(push, "block") >= self.depth_mm or not mask[PUSH1]):
                return GRIP
            return PUSH1 if mask[PUSH1] else LEAVE
        if at.phase == LOOKING:
            # 옆에서 본 읽기는 치우침이 없어 그 값 그대로 같은 문턱에 댄다
            seen = np.nan_to_num(a[-1], nan=0.0)
            drag = max(float(seen[r("above")]), float(seen[r("beside")]))
            return LEAVE if self.careful and drag > self.drag_stop else GRIP
        pull = a[a[:, r("phase")] == PULLING]
        follow = max(
            mid(pull, "above") - mid(push, "above"), mid(pull, "beside") - mid(push, "beside")
        )
        return RELEASE if self.careful and follow > self.follow_stop else PULL


def lift_mm(reads: Any) -> float:
    """문 뒤에, 물기 전보다 블록의 나온 끝이 들린 양 (읽은 값. 눌렸으면 음수)."""
    a, r = np.asarray(reads), sn.READ.index
    push, pull = a[a[:, r("phase")] == PUSHING], a[a[:, r("phase")] == PULLING]
    before = push[-3:, r("end_up")]
    before = before[~np.isnan(before)]
    return float(pull[-1, r("end_up")]) - (float(np.median(before)) if len(before) else 0.0)


@dataclass(frozen=True)
class Level(Rule):
    """규칙과 같되, 당길 때 나온 끝이 들려 있으면 손을 낮추며, 눌려 있으면 높이며 당긴다. 갈래 007의 실물 판 프로그램이 하는 일에
    가깝다 (`tower_grip.pull_out`): 규칙(3 mm씩 곧게)보다 실물 판의 당기기에 맞는 바탕이다."""

    lift: float = 0.25
    """이만큼 넘게 들리거나 눌렸으면 맞춘다 [mm] (읽기 잡음 0.1 mm쯤의 두 배 넘게)"""

    def __call__(self, at: Attempt, rng: np.random.Generator) -> int:
        want = super().__call__(at, rng)
        if want != PULL:
            return want
        lift = lift_mm(at.reads)
        want = PULL_DOWN if lift > self.lift else PULL_UP if lift < -self.lift else PULL
        return want if at.mask()[want] else PULL


# 갈래 007의 실물 판 프로그램이 당길 때 쓰는 문턱 (`tower_grip.py`의 같은 이름)
RISE_MM, LOW_MM, DOWN_MM, DEEPEST_MM = 0.4, 0.2, 0.5, 3.0
STOPS_MM, LAST_STOP_MM = (3.0, 4.0, 4.0, 4.0), 5.0
HALF_WAY_MM, BACK_FROM_MM, RETRIES = 25.0, 9.0, 3
CLEAR_RUN_MM = 6.5
DID = -1
"""고르는 쪽이 손짓을 고르지 않고 스스로 움직였다 (`Program`)"""


SEEN = {"+1 out": 0.97, "+1 mid": 0.88, "-1 out": 0.97, "-1 mid": 0.97}
"""당기며 선 걸음에서 둘레 블록의 면이 읽히는 몫: 바로 위(+1)아래(-1)층의 끝면 가운데 나가는 쪽(out) 블록과 가운데(mid) 블록. 실물 당기기 다섯(12-23의
셋, 12-27의 둘)의 짧은 걸음 26개를 갈래 007의 눈(`tower_follow`)으로 다시 읽어 셌다: 셋은 26번 모두, 위층의 가운데 블록은 23번 (문 뒤의 첫 장에서
가려 있던 물기 하나). 12-27까지의 눈은 앞 장과만 견줘 67 ~ 83 %였고, 도로 넣은 뒤로는 위층을 읽지 못했다"""
WENT_MM, FACE_MM = 0.2, 0.25
"""읽기의 틀림: 관절로 셈한 손의 움직임이 틀리는 양(모든 면이 같이 간 것처럼 보인다)과, 면마다의 흩어짐"""


class Tilt:
    """문 블록의 나온 끝이 물기 전보다 들린 각을 읽는 눈 (`TILT_READ_DEG`)."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng, self.off = rng, float(rng.normal(0.0, TILT_READ_DEG[0]))

    def __call__(self, at: Attempt) -> float:
        return at.pitch + self.off + float(self.rng.normal(0.0, TILT_READ_DEG[1]))


class Around(Following):
    """당기며 선 걸음마다 앞 걸음과 견줘 둘레 블록이 따라온 양을 읽는다 (갈래 007 `tower_grip.Around.step`)."""

    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__()
        self.rng = rng

    def faces(self, at: Attempt) -> dict[str, float]:
        """이번 걸음에 읽힌 면마다 당기는 쪽으로 따라온 양 [mm] (`SEEN`의 이름)."""
        a, b = at.poses[-2], at.poses[-1]
        middle = np.mean([T[:3, 3] for T in at.start.values()], axis=0)
        # 카메라는 손에 있다: 손이 셈한 만큼 가지 못하면(당기는 힘에 팔이 휜다) 모든 면이 그만큼 같이 간 것처럼 보인다
        sent = COLS.index("sent")
        palm = float((at.hands[-1][:3] - at.hands[-2][:3]) @ at.out) * 1e3
        short = float(at.rows[-1][sent] - at.rows[-2][sent]) - palm
        short += float(self.rng.normal(0.0, WENT_MM))
        went: dict[str, float] = {}
        for i, slot in enumerate(ORDER):
            dn = slot[0] - at.layer
            if abs(dn) != 1 or not a[i, 3:].any():
                continue
            first = at.start[slot][:3, 3] if slot in at.start else a[i, :3]
            along = float((first - middle) @ at.out) * 1e3
            if along > -12.5:
                gone = float((b[i, :3] - a[i, :3]) @ at.out) * 1e3
                went[f"{dn:+d} {'out' if along > 12.5 else 'mid'}"] = gone
        got: dict[str, float] = {}
        for name, share in SEEN.items():
            luck, off = float(self.rng.random()), float(self.rng.normal(0.0, FACE_MM))
            if name in went and luck < share:
                got[name] = went[name] + short + off
        return got

    def said(self, at: Attempt, run: float) -> str:
        """이번 걸음까지 보고. 긴 걸음은 읽히지 않는다."""
        return self.judge(self.faces(at), run) if run <= CLEAR_RUN_MM else ""


class Program:
    """갈래 007의 실물 판 프로그램이 당기는 법 (`tower_grip.pull_out`)을 시도 하나 동안. 블록이 떠 있으면 손을 낮추고, 서서 볼 때마다 둘레
    블록이 얼마나 따라왔는지 봐서(`Around`), 따라오면 도로 넣고 낮춰 다시 당긴다 (세 번까지). 그래도 위층이 다 따라오면 놓고, 한 블록만 따라오면
    그냥 뺀다. 물기 전에 옆면을 읽어 손을 맞추는 것은 여기에 없다: 기록의 손 높이가 맞춘 뒤에 남은 어긋남이다."""

    def __init__(self, ahead: bool = False, more: float = 1.0) -> None:
        self.tries, self.low = 0, 0.0
        self.more = more
        """위층이 따라왔을 때 그때 뜬 양의 몇 배를 낮추나"""
        self.ahead = ahead
        """지나온 자리에서 뜬 만큼을 다음 걸음에 미리 낮춘다 (갈래 007 `tower_grip.Rising`, 12-28)"""
        self.seen: dict[float, float] = {}
        """선 자리마다 낮추지 않았으면 떴을 양 [mm]"""
        self.total = 0.0
        """처음 문 자리에서 다 나올 때까지 당길 길이 [mm]"""
        self.around: Around | None = None
        self.enough = False
        """세 번 낮춰도 한 블록이 따라왔다: 더 보지 않고 뺀다"""

    def lower(self, at: Attempt, mm: float) -> None:
        before, self.low = self.low, min(self.low + mm, DEEPEST_MM)
        at.nudge -= self.low - before

    def rising(self, to: float) -> float:
        """그 자리에서 뜰 양: 가 본 데면 그때 잰 것, 더 멀면 마지막 두 자리에서 이어 셈한 것."""
        if to in self.seen:
            return self.seen[to]
        gone = sorted(a for a in self.seen if a < to)
        last = self.seen[gone[-1]] if gone else 0.0
        if len(gone) < 2:
            return last
        slope = (last - self.seen[gone[-2]]) / (gone[-1] - gone[-2])
        return last + max(slope, 0.0) * min(to - gone[-1], LAST_STOP_MM)

    def step_mm(self, sent: float) -> float:
        """다음에 설 데까지 (`next_stop`)."""
        left = self.total - sent
        inside = left + tw.LENGTH * 1e3 - FREE_MM  # 탑 안에 남은 길이
        if inside > HALF_WAY_MM:
            gone = 0.0
            for step in STOPS_MM:
                gone += step
                if gone > sent + 0.5:
                    return gone - sent
            return LAST_STOP_MM
        return left if left <= HALF_WAY_MM / 2 else left / 2

    def __call__(self, at: Attempt, dice: np.random.Generator) -> None:
        if self.around is None:
            self.total = max(FREE_MM - at.value("block") + 1.0, PULL_MM)
            self.around = Around(at.rng.spawn(1)[0])
        at.k += 1
        lift = lift_mm(at.reads)
        self.seen[at.sent] = lift + self.low
        if lift > RISE_MM:
            self.lower(at, min(lift, 1.0) + LOW_MM)
            if at.sent == 0.0:
                at._pull(0.0, 0.0)  # 당기기 전에 먼저 내려놓는다
        run = self.step_mm(at.sent)
        run = run if run > 0.5 else PULL_MM  # 셈한 만큼 당겼는데 덜 나왔다
        if self.ahead and (more := self.rising(at.sent + run) - self.low) > RISE_MM:
            self.lower(at, min(more, 1.0) + LOW_MM)
        at._pull(run, 0.0)
        at.after(PULL if run <= CLEAR_RUN_MM else PULL_FAR)
        if at.done or self.enough or not (what := self.around.said(at, run)):
            return
        if self.tries == RETRIES:
            if what == "all":
                at.step(RELEASE)
            self.enough = True
            return
        self.tries += 1
        if at.sent <= BACK_FROM_MM:
            at._pull(-at.sent, 0.0)
        self.lower(at, max(DOWN_MM, self.more * min(lift_mm(at.reads), 1.5) + LOW_MM))
        at._pull(0.0, 0.0)
        at.after(PULL_DOWN)
        self.around.reset()


class Learned:
    """배운 값 망(`senses.QPolicy`)으로 고른다."""

    def __init__(self, path: str, eps: float, doubt: float) -> None:
        self.policy = sn.QPolicy(path, eps, doubt)

    def __call__(self, at: Attempt, rng: np.random.Generator) -> int:
        same_eyes(self.policy, at)
        x = sn.features(np.asarray(at.reads), at.layer, at.slot[1])
        return self.policy.pick(x, at.mask(), rng)


def same_eyes(policy: sn.QPolicy, at: Attempt) -> None:
    """값 망이 배운 눈과 이 시도의 눈이 같은가: 위층 칸의 뜻이 달라, 다르면 견줌이 뜻을 잃는다 (`run --ends`)."""
    if policy.ends != (at.senses.ends is not None):
        want = "끝면 층만 읽는 눈(run --ends)" if policy.ends else "판의 눈(--ends 없이)"
        raise ValueError(f"이 값 망은 위층을 {want}으로 배웠다: 시도의 눈이 다르다")


class Parts:
    """단계마다 고르는 쪽을 달리한다: 적어 준 단계(push, look, pull)는 배운 값 망이, 나머지는 규칙이 고른다. 배운 정책이 어느 단계에서
    규칙보다 낫고 못한지 가르고, 실물에는 나은 단계부터 올리려는 것이다."""

    def __init__(
        self,
        path: str,
        phases: str,
        rule: Rule | None = None,
        pull: Callable[[], Callable[[Attempt, np.random.Generator], None]] | None = None,
        squaring: "Squaring" = (CLOSE_DEG, 0.0, None),
        eps: float = 0.0,
    ) -> None:
        """phases가 비면 배운 것 없이 규칙이 다 고른다. pull을 주면 당기기는 시도마다 새로 만든 그것이 스스로 한다 (답은 `DID`). eps는 값 망의
        손짓 가운데 아무거나 고르는 몫이다."""
        self.learned = Learned(path, eps, 0.0) if phases else None
        self.rule, self.pull, self.squaring = rule or Rule(), pull, squaring
        self.at: Attempt | None = None
        names = {"push": PUSHING, "look": LOOKING, "pull": PULLING}
        self.mine = {names[p] for p in phases.split("+")} if phases else set()

    def __call__(self, at: Attempt, rng: np.random.Generator) -> int:
        at.close_deg, at.aim_deg, at.pinch = self.squaring
        if at.phase == PULLING and self.pull is not None:
            if at is not self.at:
                self.at, self.way = at, self.pull()
            self.way(at, rng)
            at.by_program = True
            return DID
        if self.learned is not None and at.phase in self.mine:
            return self.learned(at, rng)
        return self.rule(at, rng)


class Seen:
    """밀기는 손목 카메라 그림을 본 SmolVLA가 고르고(`vla_act.py`가 띄운 서버에 걸음마다 묻는다), 그 밖의 단계(옆에서 보기, 당기기)는
    값 망이 고른다. SmolVLA가 내는 것은 (더 갈 양 mm, 그만의 몫)이다: 그만이면 블록이 물 만큼 나왔을 때 물기, 아니면 그만두기로 옮긴다."""

    def __init__(self, address: str, rest: str) -> None:
        self.conn = Client(address, family="AF_PIPE")
        self.rest = Learned(rest, 0.0, 0.0)
        self.at: Attempt | None = None
        self.key = 0

    def __call__(self, at: Attempt, rng: np.random.Generator) -> int:
        if at.phase != PUSHING:
            return self.rest(at, rng)
        if at is not self.at:
            # 밀기마다 열쇠 하나: 서버가 이 밀기의 카메라 자리와 겉모습을 한 번 뽑아 끝까지 쓴다
            self.at, self.key = at, int(rng.integers(2**62))
        self.conn.send(
            {
                "key": self.key,
                "layer": at.layer,
                "place": at.slot[1],
                "hand": at.hands[-1],
                "flex": at.value("flex"),
                "poses": at.poses[-1],
                "read": dict(zip(sn.READ, (float(v) for v in at.reads[-1]), strict=True)),
            }
        )
        mm, stop = self.conn.recv()
        m = at.mask()
        if stop <= 0.5:
            if mm >= 2.5 and m[PUSH4]:
                return PUSH4
            if m[PUSH1]:
                return PUSH1
        return GRIP if m[GRIP] else LEAVE


_CHOOSERS: dict[str, Chooser] = {}
Squaring = tuple[float, float, float | None]
"""물기 전에 손의 기울기를 맞추는 문턱과 맞출 기울기 [°], 무는 힘 [N] (없으면 기록의 폭까지)"""


def pull_of(
    words: list[str],
) -> tuple[Callable[[], Callable[[Attempt, np.random.Generator], None]] | None, Squaring]:
    """당기는 법과, 무는 법(문턱, 맞출 기울기, 힘): program은 실물 판 프로그램, `pull=<q.npz>`는 당기기를 배운 값
    망(`pull_learn.py`), `way=<이름>`은 `pull_ways.WAYS`의 법이다. 이름 뒤에 `@문턱+기울기~힘`을 붙인다 (`pull_ways.squaring`)."""
    if "program" in words:
        return Program, (CLOSE_DEG, 0.0, None)
    name = next((w for w in words if w.startswith(("pull=", "way="))), "")
    if not name:
        return None, (CLOSE_DEG, 0.0, None)
    import pull_ways as pw

    way, close, aim, newton = pw.squaring(name.removeprefix("way="))
    return lambda: pw.way_of(way), (close, aim, newton)


def chooser(spec: str, rng: np.random.Generator) -> Chooser:
    """고르는 쪽을 이름으로: habit(시도마다 새 버릇), rule, always, q|<npz>[|<아무거나 고르는 몫>[|<의심>]],
    vla|<`vla_act.py`가 찍은 주소>|<밀기 밖의 단계를 고를 값 망 npz>, parts|<npz>|<배운 값 망이 고를 단계들: push+look+pull 가운데>,
    tap|<npz>[|again][|<수>][|<단계들>][|turns][|pair][|middle][|prior][|from=<층>][|level][|program][|pull=<당기기를 배운 npz>][|way=<`pull_ways`의 법>][|bites=<놓은 블록을 무는 횟수>][|eps=<아무거나 고르는 몫>] (손짓은 값 망이 고르고, 손댈 블록도 톡 쳐 보고 값 망이 고른다: `Taps`.
    단계들을 적으면 그 단계만 값 망이 고르고 나머지는 규칙이다: 실물 판 프로그램은 밀기만 값 망이 고르므로 `tap|<npz>|6|push`로 견준다.
    level을 더 적으면 그 규칙이 뜬 만큼 손을 맞추며 당기고(`Level`), program을 더 적으면 실물 판 프로그램이 당기는 법대로 당긴다
    (`Program`): 실물 판과 가장 가까운 조합은 `tap|<npz>|6|push|middle|program`이다), rule|middle|<당기는 법> (톡 없이 같은 차례로 규칙이
    밀고 당기기는 그 법: 배운 것이 규칙보다 나은지 견줄 바탕은 rule|middle|program이다)."""
    if spec == "habit":
        return Habit.draw(rng)
    if spec not in _CHOOSERS:
        if spec in ("rule", "always"):
            _CHOOSERS[spec] = Rule(careful=spec == "rule")
        elif spec.startswith("rule|middle|"):
            _CHOOSERS[spec] = Parts("", "", None, *pull_of(spec.split("|")))
        else:
            kind, path, *rest = spec.split("|")
            if kind == "vla":
                _CHOOSERS[spec] = Seen(path, rest[0])
            elif kind == "parts":
                _CHOOSERS[spec] = Parts(path, rest[0])
            elif kind == "tap":
                words = ("again", "turns", "pair", "middle", "prior", "level", "program")
                eps = next((float(r[4:]) for r in rest if r.startswith("eps=")), 0.0)
                phases = next(
                    (r for r in rest if r not in words and not r.isdigit() and "=" not in r), ""
                )
                rule = Level() if "level" in rest else Rule()
                _CHOOSERS[spec] = (
                    Parts(path, phases, rule, *pull_of(rest), eps)
                    if phases
                    else Learned(path, eps, 0.0)
                )
            else:
                eps, doubt = (float(v) for v in [*rest, "0", "0"][:2])
                _CHOOSERS[spec] = Learned(path, eps, doubt)
    return _CHOOSERS[spec]


# ---- 톡 쳐 보고 고르기 ----


def tapped(reads: Any) -> bool:
    """톡이 끝났나: `senses.tapped` (실물 판 프로그램도 같은 것으로 가른다)."""
    return sn.tapped(reads)


RUN_LAYERS = (4, 12)
"""실물 판 프로그램이 손대는 층 (12-27 리허설 e1의 후보. 3층은 팔이 닿지 않는다). 아래 끝은 돌림판이 놓인 자리에 달렸다: 갈래 007의
`table_poses.json`에서 미는 자세가 있는 층이 축 (200, 192)에서는 3층, (168, 192)에서는 5층, (146, 187)에서는 6층부터다 (`from=6`)"""
PRESSED = 4
"""실물 판 프로그램이 먼저 치는 층: 위에 이만큼 넘게 얹힌 층 (갈래 007 `push_tower.py`의 같은 이름)"""
PER_TOOL = 2
"""실물 판 프로그램이 도구를 한 번 받아 밀어 내는 블록 수 (갈래 007의 --per-tool의 기본값)"""
CAME_OUT = ("out", "let-go", "slipped", "dropped")
"""끝까지 밀려 나와 물어 본 시도의 끝들"""


def run_order(spots: Collection[Slot]) -> list[Slot]:
    """실물 판 프로그램이 블록에 손대는 차례 (갈래 007 `push_tower.py`의 candidates): 가운데 블록부터, 위에 `PRESSED`층 넘게 얹힌 층부터, 그
    안에서는 위층부터. 거기 있는 "넘어갈 걱정"과 "놓을 층"의 차례는 옮기지 않았다."""
    top = LAYERS[1] + 1
    return sorted(spots, key=lambda s: (s[1] != 0, max(0, PRESSED - (top - s[0])), -s[0], s[1]))


def reach_of(who: str) -> tuple[int, int]:
    """고르는 쪽의 이름마다 손댈 층 (아래, 위). `from=<층>`을 적으면 그 층부터다."""
    words = who.split("|")
    low, high = RUN_LAYERS if "middle" in words else LAYERS
    return next((int(w[5:]) for w in words if w.startswith("from=")), low), high


def untapped(
    who: str, spots: list[Slot], tried: Collection[Slot], rng: np.random.Generator
) -> Slot | None:
    """톡 없이 두는 판이 손댈 블록: 아무거나, middle을 적었으면 실물 판 프로그램의 차례로 아직 안 해 본 것 (다 해 봤으면 None)."""
    if "middle" not in who.split("|"):
        return spots[int(rng.integers(len(spots)))]
    return next((s for s in run_order(spots) if s not in tried), None)


class Taps:
    """톡 쳐 보고 손댈 블록을 고른다 (판 하나 동안의 기억).

    밀어 볼 수 있는 블록마다 닿은 뒤 `TAP_MM`걸음만 밀어 보고 물러난다. 그 자리의 읽기에서 값 망이 "더 밀어 갈 때"에 매긴 값이
    블록의 값이다: 가장 높은 블록부터 시도한다. 한 번 시도한 블록은 다시 고르지 않는다. again이면 시도마다 남은 블록을 다 다시 쳐 본다
    (탑이 달라졌으니 값도 달라졌을 수 있다). 수를 적으면(`tap|<값 망>|6`) 쳐 보고 아직 손대지 않은 블록을 시도마다 그만큼까지 채운다
    (갈래 007의 --tap 6). 그때 again은 쓰지 않는다. turns를 더 적으면 12-27까지의 실물 판 프로그램의 차례다: 도구를 받을 때 한 번만
    채우고, `PER_TOOL`개가 나오거나 쳐 본 것이 떨어질 때까지 그 안에서 값이 높은 차례로 민다. pair를 더 적으면 시도마다 바로 빼지 않고
    `PER_TOOL`개를 밀어 놓은 뒤에 차례로 뺀다 (도구를 한 번 끼워 둘을 미는 판: 갈래 007의 --per-tool 2). middle을 더 적으면 칠 블록을 아무거나
    뽑지 않고 실물 판 프로그램의 차례로 친다 (`push_tower.py`의 candidates와 tap_some): 가운데 블록부터, 위에 `PRESSED`층 넘게 얹힌 층의
    위층부터. 그만큼 쳤어도 밀 만한 것이 하나도 없으면 더 친다. 거기에 prior를 더 적으면 그 차례 대신 배운 차례로 친다: 아무것도 안 건드린
    블록에 값 망이 매기는 값(층과 자리만 안다)이 높은 것부터."""

    def __init__(self, spec: str, seed: int = 0) -> None:
        _, path, *rest = spec.split("|")
        self.policy = sn.QPolicy(path)
        self.again = bool(rest) and rest[0] == "again"
        self.most = next((int(r) for r in rest if r.isdigit()), 0)
        """쳐 보고 아직 손대지 않은 블록을 이만큼까지만 둔다 (0이면 밀어 볼 수 있는 블록을 다 쳐 본다)"""
        self.dice = np.random.default_rng([seed, 11])
        """쳐 볼 블록을 뽑는 난수 (한도가 있을 때만 쓴다): 탑과 팔의 난수와 갈라 둔다"""
        self.seen: dict[Slot, tuple[float, float]] = {}
        """쳐 본 블록의 (값, 민 쪽)"""
        self.stop: dict[Slot, float] = {}
        """쳐 본 자리에서 값 망이 "그만두기"에 매긴 값 (값이 이보다 낮은 블록은 값 망 스스로도 밀지 않을 블록이다)"""
        self.done: set[Slot] = set()
        self.turns = "turns" in rest
        """도구를 받을 때 한 번만 채운다"""
        self.outs = 0
        """이번 도구 차례에 밀려 나온 블록 수"""
        self.pair = "pair" in rest
        """PER_TOOL개를 밀어 놓은 뒤에 뺀다"""
        self.middle = "middle" in rest
        """실물 판 프로그램의 차례로 친다"""
        self.prior = "prior" in rest
        """middle일 때, 배운 차례로 친다"""

    def ended(self, result: str) -> None:
        """고른 블록의 시도가 이렇게 끝났다."""
        self.outs += result in CAME_OUT

    def todo(self, spots: list[Slot]) -> list[Slot]:
        if not self.most:
            return [s for s in spots if s not in self.done and (self.again or s not in self.seen)]
        have = sum(s in self.seen and s not in self.done for s in spots)
        if self.turns:
            if have and self.outs < PER_TOOL:
                return []
            self.outs = 0
        fresh = [s for s in spots if s not in self.done and s not in self.seen]
        if self.middle:
            fresh = run_order(fresh)
            return sorted(fresh, key=self.hope, reverse=True) if self.prior else fresh
        order = self.dice.permutation(len(fresh))[: max(self.most - have, 0)]
        return [fresh[i] for i in sorted(order)]

    def hope(self, slot: Slot) -> float:
        """아직 안 쳐 본 블록에 값 망이 매기는 값: 탑의 어느 자리인지만 안다."""
        none = sn.features(np.zeros((1, len(sn.READ))), *slot)
        q = self.policy.values(none).mean(axis=0)
        return round(float(max(q[PUSH1], q[PUSH4])), 3)

    def full(self, spots: list[Slot]) -> bool:
        """실물 판 프로그램의 차례로 칠 때, 이제 그만 쳐도 되나: 쳐 보고 손대지 않은 것이 수를 채웠고 그 가운데 밀 만한 것이 있다."""
        known = [s for s in spots if s in self.seen and s not in self.done]
        worth = any(self.seen[s][0] > self.stop.get(s, -np.inf) for s in known)
        return self.middle and len(known) >= self.most and worth

    def worth(self, at: "Attempt") -> tuple[float, float]:
        """(더 밀어 갈 때의 값, 그만둘 때의 값): 망들이 손짓마다 매긴 값의 평균에서, 두 밀기 손짓 가운데 큰 것과 LEAVE."""
        same_eyes(self.policy, at)
        q = self.policy.values(sn.features(np.asarray(at.reads), at.layer, at.slot[1])).mean(axis=0)
        return float(max(q[PUSH1], q[PUSH4])), float(q[LEAVE])

    def tap(
        self,
        t: tw.Tower,
        slot: Slot,
        rng: np.random.Generator,
        world: str,
        traces: Traces,
        axis: tuple[float, float],
    ) -> "Attempt":
        """블록 하나를 톡 쳐 본다. 값을 적고, 물러난 시도를 돌려준다 (떨어뜨렸으면 그 끝 그대로)."""
        sign = float(rng.choice((-1.0, 1.0)))
        at = Attempt(t, slot, sign, rng, world, traces, axis)
        while not at.done and not tapped(at.reads) and at.k < TAP_MOST and at.mask()[PUSH1]:
            at.step(PUSH1)
        if not at.done:
            value, self.stop[slot] = self.worth(at)
            self.seen[slot] = (value, sign)
            at.step(LEAVE)
        return at

    def best(self, spots: list[Slot], out: Collection[Slot] = ()) -> tuple[Slot, float] | None:
        """쳐 본 블록 가운데 아직 밀어 볼 수 있고 시도하지 않은 것에서 값이 가장 높은 것과 민 쪽. 밀어 놓고 아직 안 뺀 블록(out)이 있으면
        그 바로 위아래층은 뒤로 미루고, 고른 것도 그만두는 쪽이 나으면 더 밀지 않는다 (갈래 007의 차례)."""
        left = [s for s in spots if s in self.seen and s not in self.done]
        if not left:
            return None
        beside = {layer + d for layer, _ in out for d in (-1, 1)}
        slot = max(left, key=lambda s: (s[0] not in beside, self.seen[s][0]))
        if out and self.seen[slot][0] <= self.stop[slot]:
            return None
        self.done.add(slot)
        return slot, self.seen[slot][1]


# ---- 판 하나 ----


def candidates(
    t: tw.Tower,
    within: float = 0.003,
    out: Collection[Slot] = (),
    layers: tuple[int, int] = LAYERS,
) -> list[Slot]:
    """밀어 볼 수 있는 자리: 제자리에 있고(within 안), 빼도 그 층에 가운데 블록이나 양옆 블록이 남는 것. 밀어 놓은 블록(out)은 이미
    빠진 것으로 본다."""
    spots: list[Slot] = []
    for layer in range(layers[0], layers[1] + 1):
        have = {i for i in (-1, 0, 1) if (layer, i) in t.poses and (layer, i) not in out}
        for i in have:
            rest = have - {i}
            if not (0 in rest or rest == {-1, 1}):
                continue
            T = t.poses[(layer, i)]
            along = T[0, 3] if layer % 2 else T[1, 3]
            if abs(along) < within:
                spots.append((layer, i))
    return spots


def blind_game(seed: int, share: float) -> bool:
    """이 판은 도구의 표식이 안 읽혀 휨이 끝까지 비는가 (`run --blind`의 몫만큼). 탑의 난수와 갈라, 같은 탑이면 누가 두든 같다."""
    return bool(np.random.default_rng([seed, 12]).random() < share)


def play(job: tuple[int, int, str]) -> dict[str, Any]:
    """판 하나: 씨앗의 탑에서 시도 tries번. 다른 블록이 떨어지면 거기서 끝난다. who는 손짓을 고르는 쪽(`chooser`)이다."""
    seed, tries, who = job
    began = time.perf_counter()
    _BLIND_NOW[0] = blind_game(seed, _BLIND[0])
    rng = np.random.default_rng([seed, 8])
    dice = np.random.default_rng([seed, 9])
    """고르는 쪽의 난수: 탑과 팔의 난수와 갈라 두어, 같은 씨앗이면 누가 고르든 첫 시도의 탑과 블록과 틀림이 같다"""
    names, shares = zip(*WORLD_MIX, strict=True)
    world = str(rng.choice(names, p=np.asarray(shares) / sum(shares)))
    t = tw.draw_real(np.random.default_rng(seed), rl.WORLDS[world][0])
    traces = _TRACES[0] if _TRACES else Traces.load()
    foot = np.mean([T[:2, 3] for s, T in t.poses.items() if s[0] == 1], axis=0)
    off = np.random.default_rng([seed, 10]).normal(0.0, AXIS_OFF_MM * 1e-3, 2)
    axis = (float(foot[0] + off[0]), float(foot[1] + off[1]))
    attempts: list[dict[str, Any]] = []
    taps = Taps(who, seed) if who.startswith("tap|") else None
    reach, tried = reach_of(who), set[Slot]()
    bites = next((int(w[6:]) for w in who.split("|") if w.startswith("bites=")), 1)
    waiting: list[tuple[int, Attempt, Chooser, float]] = []
    """밀어 놓고 아직 안 뺀 시도들 (번째, 시도, 고르는 쪽, 든 시간): pair일 때만"""

    def go_on(n: int, at: Attempt, choose: Chooser, spent: float = 0.0, hold: bool = False) -> bool:
        """시도를 끝까지(hold이면 물기 앞까지) 잇고 적는다. 판을 이어 갈 수 있으면 참."""
        tic = time.perf_counter()
        while not at.done:
            action = choose(at, dice)
            if hold and action == GRIP:
                at.park()
                waiting.append((n, at, choose, time.perf_counter() - tic))
                return True
            if action != DID:
                at.step(action)
        got = at.pack()
        got["meta"].update(seed=seed, attempt=n, who=who.split("|")[0], program=at.by_program)
        got["meta"]["bite"] = at.bites
        got["meta"]["habit"] = asdict(choose) if isinstance(choose, Habit) else {}
        got["meta"]["cpu_s"] = round(spent + time.perf_counter() - tic, 1)
        attempts.append(got)
        if taps is not None:
            taps.ended(at.result)
        if at.result == "let-go" and at.bites < bites:
            # 놓은 블록은 도구 없이 다시 문다: 시도로 세지 않는다 (실물 판 프로그램의 `ready`)
            again = at.once_more(np.random.default_rng([seed, n, 28, at.bites]))
            return go_on(n, again, chooser(who, dice))
        return at.result not in ("fell", "broken")

    def pull_out() -> bool:
        """밀어 놓은 블록들을 민 차례로 뺀다."""
        while waiting:
            n, at, choose, spent = waiting.pop(0)
            at.resume()
            at.step(GRIP)
            if not go_on(n, at, choose, spent):
                return False
        return True

    n, standing = 0, True
    while standing and n < tries:
        out = [at.slot for _, at, _, _ in waiting]
        spots = candidates(t, out=out, layers=reach)
        if not spots:
            break
        if taps is None:
            slot = untapped(who, spots, tried, rng)
            if slot is None:
                break
            sign = float(rng.choice((-1.0, 1.0)))
        else:
            for spot in taps.todo(spots):
                if taps.full(candidates(t, TAPPED_IN_M, out, reach)):
                    break
                if spot not in candidates(t, out=out, layers=reach):
                    continue  # 앞의 톡에 밀려 제자리를 벗어났다
                tic = time.perf_counter()
                probe = taps.tap(t, spot, rng, world, traces, axis)
                got = probe.pack()
                got["meta"].update(seed=seed, attempt=n, who="tap", tap=True, habit={})
                got["meta"]["value"] = round(taps.seen[spot][0], 4) if spot in taps.seen else None
                got["meta"]["stop_value"] = round(taps.stop[spot], 4) if spot in taps.stop else None
                got["meta"]["cpu_s"] = round(time.perf_counter() - tic, 1)
                attempts.append(got)
                if probe.result in ("fell", "broken"):
                    standing = False
                    break
            pick = taps.best(candidates(t, TAPPED_IN_M, out, reach), out) if standing else None
            if pick is None:
                if not (standing and waiting):
                    break
                standing = pull_out()  # 더 밀 만한 것이 없다: 밀어 놓은 것부터 뺀다
                continue
            slot, sign = pick
        tried.add(slot)
        at = Attempt(t, slot, sign, rng, world, traces, axis)
        standing = go_on(n, at, chooser(who, dice), hold=taps is not None and taps.pair)
        n += 1
        if standing and len(waiting) >= PER_TOOL:
            standing = pull_out()
    if standing:
        pull_out()
    for k, at, _, _ in waiting:  # 밀어 놓은 채 판이 끝났다 (탑이 무너졌다)
        at.done, at.result = True, "parked"
        got = at.pack()
        got["meta"].update(seed=seed, attempt=k, who=who.split("|")[0], habit={}, cpu_s=0.0)
        attempts.append(got)
    return {"seed": seed, "attempts": attempts, "cpu_s": round(time.perf_counter() - began, 1)}


_TRACES: list[Traces] = []
_LOOK = [True]
"""시도가 물기 전에 옆에서 보는가 (일꾼마다 `_init`이 정한다)"""
_EYES = ["twin"]
"""당기기 단계를 읽는 눈 (`senses.Senses`의 eyes. 일꾼마다 `_init`이 정한다)"""
_ENDS = [False]
"""위층이 간 양을 끝면이 보이는 층만으로 읽는가 (`senses.Ends`. 일꾼마다 `_init`이 정한다)"""


_BLIND = [0.0]
"""휨이 안 읽히는 판의 몫 (일꾼마다 `_init`이 정한다)"""
_BLIND_NOW = [False]
"""지금 두는 판이 그런 판인가 (`play`가 판마다 정한다)"""


def _init(look: bool = True, eyes: str = "twin", ends: bool = False, blind: float = 0.0) -> None:
    _LOOK[0] = look
    _EYES[0] = eyes
    _ENDS[0] = ends
    _BLIND[0] = blind
    if sys.platform == "win32":
        # 낮은 우선순위: 다른 일(원격, 편집기)이 늘 먼저 CPU를 받는다
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    _TRACES.append(Traces.load())


def net_ends(who: str) -> bool | None:
    """고르는 쪽의 이름에 값 망이 들어 있으면, 그 망이 위층을 끝면이 보이는 층만으로 읽게 배웠는가 (값 망이 없는 이름이면 None)."""
    kind, *rest = who.split("|")
    at = {"q": 0, "parts": 0, "tap": 0, "vla": 1}.get(kind)
    if at is None or len(rest) <= at:
        return None
    return sn.QPolicy(rest[at]).ends


def eyes_for(who: str, ends: bool) -> bool:
    """이 판들을 어느 눈으로 읽을까. 값 망이 고르는 판은 그 망이 배운 눈을 따른다: 견주는 스크립트가 눈을 따로 적지 않아도 어긋나지
    않는다. 값 망이 없는 판(버릇, 규칙)은 준 대로다 (`run --ends`). 판의 눈으로 배운 값 망에 --ends를 주면 멈춘다."""
    taught = net_ends(who)
    if taught is None or taught == ends:
        return ends
    if ends:
        raise ValueError("이 값 망은 위층을 판의 눈으로 배웠다: --ends를 빼고 돌린다")
    return True


def run(o: argparse.Namespace) -> None:
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(o.first, o.first + o.seeds))
    began = time.time()
    ends = eyes_for(o.who, o.ends)
    if ends and not o.ends:
        print(
            "값 망이 위층을 끝면이 보이는 층만으로 읽게 배웠다: 그 눈으로 읽으며 둔다", flush=True
        )
    with ProcessPoolExecutor(
        o.jobs, initializer=_init, initargs=(not o.straight, o.eyes, ends, o.blind)
    ) as pool:
        for a in range(0, len(seeds), o.chunk):
            part = out / f"part-{seeds[a]:07d}.npz"
            if part.exists():
                continue
            games = list(
                pool.map(play, [(s, o.tries, o.who) for s in seeds[a : a + o.chunk]], chunksize=1)
            )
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
            done = min(a + o.chunk, len(seeds))
            print(
                f"{done}/{len(seeds)} 판, 시도 {len(tries)}, 걸음 {first[-1]}, {time.time() - began:.0f} s",
                flush=True,
            )


def load(folder: str | Path, poses: bool = False) -> dict[str, Any]:
    """폴더와 그 아래 폴더의 조각을 이어 붙인다. 블록 자세는 커서 달라고 할 때만 읽는다."""
    parts = sorted(p for p in Path(folder).rglob("part-*.npz") if ".tmp" not in p.name)
    if not parts:
        raise FileNotFoundError(f"{folder}에 조각이 없다")
    keys = ("rows", "poses", "hands") if poses else ("rows",)
    got: dict[str, list[Any]] = {k: [] for k in keys}
    meta: list[dict[str, Any]] = []
    sizes: list[int] = []
    for p in parts:
        with np.load(p) as z:
            for k in keys:
                got[k].append(z[k])
            meta += json.loads(str(z["meta"]))
            sizes += np.diff(z["first"]).tolist()
    return {
        **{k: np.concatenate(v) for k, v in got.items()},
        "first": np.cumsum([0, *sizes]),
        "meta": meta,
    }


RESULTS = {
    "out": "빼냄",
    "fell": "다른 블록이 떨어짐",
    "left": "밀다가 그만둠",
    "let-go": "당기다가 놓음",
    "no-room": "손 자리 없음",
    "slipped": "놓침",
    "dropped": "밀려서 빠져 떨어짐",
    "timeout": "걸음 수가 다 됨",
    "broken": "물리가 터짐",
    "parked": "밀어 놓은 채 판이 끝남",
}


def tries_of(meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """시도마다 하나씩: 톡은 빼고, 놓은 블록을 다시 물었으면 (`bites=2`) 마지막 물기의 것만 남긴다."""
    last: dict[tuple[int, int], dict[str, Any]] = {}
    for m in meta:
        if not m.get("tap"):
            last[(m["seed"], m["attempt"])] = m
    return list(last.values())


def show(o: argparse.Namespace) -> None:
    book = load(o.folder)
    every = book["meta"]
    games = sorted({m["seed"] for m in every})
    took = sum(m["cpu_s"] for m in every)
    steps = int(book["first"][-1]) - len(every)
    # 톡(쳐 보고 물러난 것)은 시도로 세지 않는다: 아래의 표와 점수는 시도만 본다. 톡에 블록이 떨어진 판은 진 판으로 센다
    taps = [m for m in every if m.get("tap")]
    meta = tries_of(every)
    print(
        f"판 {len(games)}, 시도 {len(meta)}, 결정 {steps} | 시도 하나에 {took / max(len(meta), 1):.0f}초,"
        f" 결정 하나에 {took / max(steps, 1):.2f}초"
    )
    # 톡을 시작하기도 전에 블록이 떨어져 있던 것(unstable)은 앞 시도가 남긴 탑이 서 있지 못한 것이다: 톡이 떨어뜨린 것과 가른다
    tap_fell = {m["seed"] for m in taps if m["result"] == "fell" and not m.get("unstable")}
    tap_found = {m["seed"] for m in taps if m["result"] == "fell" and m.get("unstable")}
    if taps:
        print(
            f"톡 {len(taps)}번 (판마다 {len(taps) / len(games):.1f}번, 결정 {sum(m['decisions'] for m in taps)}),"
            f" 톡이 다른 블록을 떨어뜨린 판 {len(tap_fell)},"
            f" 앞 시도 뒤에 탑이 서 있지 못한 것을 톡 앞에 안 판 {len(tap_found)},"
            f" 톡에 블록이 빠져 떨어진 것 {sum(m['result'] == 'dropped' for m in taps)}"
        )
    clean = [m for m in meta if m["result"] == "out" and m["most_mm"] < CLEAN_MM]
    print("| 끝 | 시도 | 몫 | 결정 수(가운데) | 블록이 나온 양(가운데) |\n|---|---|---|---|---|")
    for key, label in RESULTS.items():
        ms = [m for m in meta if m["result"] == key]
        if not ms:
            continue
        extra = f" (그 가운데 깨끗이 {len(clean)})" if key == "out" else ""
        print(
            f"| {label}{extra} | {len(ms)} | {len(ms) / len(meta):.0%} |"
            f" {np.median([m['decisions'] for m in ms]):.0f} |"
            f" {np.median([m['block_mm'] for m in ms]):.1f} mm |"
        )
    per = {s: [m for m in meta if m["seed"] == s] for s in games}
    down = {m["seed"] for m in every if m["result"] == "fell"}
    outs = [sum(m["result"] == "out" for m in ms) for ms in per.values()]
    lost = len(down)
    goal = sum(
        sum(m["result"] == "out" for m in ms) >= 2 and s not in down for s, ms in per.items()
    )
    # 판은 블록이 떨어지면 끝나므로, 둘 넘게 빼낸 판은 모두 "둘을 빼낼 때까지 떨어뜨리지 않은 판"이다 (그 뒤 시도에 떨어뜨린 판도 든다)
    reach = sum(n >= 2 for n in outs)
    score = np.mean([sn.Reward().end(m["result"], m["over_mm"]) for m in meta])
    print(
        f"탑이 선 채 둘 넘게 빼낸 판 {goal}/{len(games)} ({goal / len(games):.0%}) | 시도마다 끝 점수 평균 {score:+.3f}"
    )
    print(f"둘을 빼낼 때까지 떨어뜨리지 않은 판 {reach}/{len(games)} ({reach / len(games):.0%})")
    # 같은 숫자를 파일로도 둔다 (실험 기록에 올릴 때 읽는다)
    counts = {key: sum(m["result"] == key for m in meta) for key in RESULTS}
    (Path(o.folder) / "summary.json").write_text(
        json.dumps(
            {
                "games": len(games),
                "attempts": len(meta),
                "decisions": steps,
                "goal_games": goal,
                "reach2_games": reach,
                "fell_games": lost,
                "outs": int(sum(outs)),
                "clean_outs": len(clean),
                "score": float(score),
                "results": counts,
                "outs_per_game": {str(n): outs.count(n) for n in sorted(set(outs))},
                "tries": max((m["attempt"] for m in meta), default=-1) + 1,
                "seeds": [int(games[0]), int(games[-1])],
                "turns": int(sum(m.get("quarters", 0) for m in meta)),
                "looked": int(sum(1 for m in meta if m.get("quarters", 0) > 0)),
                "taps": len(taps),
                "tap_decisions": int(sum(m["decisions"] for m in taps)),
                "tap_fell_games": len(tap_fell),
                "tap_found_fallen_games": len(tap_found),
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"판마다 빼낸 수: {', '.join(f'{n}개 {outs.count(n)}판' for n in sorted(set(outs)))}"
        f" | 블록이 떨어져 끝난 판 {lost}/{len(games)}"
    )
    if o.each:
        for m in meta:
            print(
                f"  탑 {m['seed']} 시도 {m['attempt'] + 1} ({m['world']}, {m['layer']}층 {m['place']:+d}, 지는 몫"
                f" {m['share']:.2f}): {RESULTS[m['result']]}, 결정 {m['decisions']}(밀기 {m['pushes']}),"
                f" 블록 {m['block_mm']:.1f} mm, 다른 블록 가장 큰 움직임 {m['most_mm']:.1f} mm,"
                f" 손 높이 틀림 {m['hidden']['high_mm']:+.2f} mm, {m['cpu_s']:.0f}초"
            )


# ---- 실물 기록에서 팔의 틀림 뽑기 ----


def traces(o: argparse.Namespace) -> None:
    import chain

    push = []
    reads = []
    for name, real in rl.load(o.drive).items():
        steps = real["steps"]
        flex = np.array([s["flex_mm"] for s in steps])
        hit = np.flatnonzero(flex > sn.TOUCH_MM)
        first = int(hit[0]) if len(hit) else len(flex)
        wide = np.concatenate([flex[:1], flex[:1], flex, flex[-1:], flex[-1:]])
        level = np.median(np.stack([wide[i : i + len(flex)] for i in range(5)]), axis=0)
        one: dict[str, Any] = {
            "name": name,
            "clean": real["verdict"] == "out",
            "flex": np.round((flex - level)[first:], 3).tolist(),
        }
        for key in ("above", "beside", "below"):
            v = np.array([np.nan if s[f"{key}_mm"] is None else s[f"{key}_mm"] for s in steps])
            ok = ~np.isnan(v)
            one[key] = np.round(np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok]), 2).tolist()
        reads.append(one)
        marks = rl.photos(real)
        path = np.array(real["path_mm"])[marks]
        sent = np.array([s["sent_mm"] for s in real["steps"]])
        along = rl.along_mm(real, True)[marks]
        push.append(
            {
                "name": name,
                "err": np.round((along - along[0]) - (sent - sent[0]), 3).tolist(),
                "side": np.round(path[:, 1] - path[0, 1], 3).tolist(),
                "up": np.round(path[:, 2] - path[0, 2], 3).tolist(),
            }
        )
    pull = []
    for name, p in chain.pulls().items():
        ts, xyz, ev = np.array(p["t"]), np.array(p["xyz"]), p["events"]
        out = np.array(p["out"]) / float(np.linalg.norm(p["out"]))
        a, b = (int(np.searchsorted(ts, ev[k])) for k in ("다 오므림", "당김 끝"))
        rel = xyz[a : b + 1] - xyz[a]
        along = np.maximum.accumulate(rel @ out)
        grid = np.arange(0.0, np.floor(along[-1]) + 1.0)
        pull.append(
            {
                "name": name,
                "side": np.round(
                    np.interp(grid, along, rel @ np.cross([0.0, 0.0, 1.0], out)), 3
                ).tolist(),
                "up": np.round(np.interp(grid, along, rel[:, 2]), 3).tolist(),
            }
        )
        print(
            f"{name}: 당긴 거리 {along[-1]:.1f} mm, 위로 {min(pull[-1]['up']):+.2f} ~ {max(pull[-1]['up']):+.2f},"
            f" 옆으로 {min(pull[-1]['side']):+.2f} ~ {max(pull[-1]['side']):+.2f} mm"
        )
    Path(o.out).write_text(
        json.dumps({"push": push, "pull": pull, "reads": reads}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"밀기 {len(push)}, 당기기 {len(pull)}, 읽기 {len(reads)} → {o.out}")


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--jobs", type=int, default=10)
    r.add_argument("--chunk", type=int, default=20)
    r.add_argument("--tries", type=int, default=TRIES)
    r.add_argument(
        "--who",
        default="habit",
        help="손짓을 고르는 쪽: habit, rule, always, q|<npz>[|<아무거나 고르는 몫>[|<의심>]]",
    )
    r.add_argument(
        "--straight",
        action="store_true",
        help="물기 전에 옆에서 보지 않는다 (실물 판 프로그램의 차례: 판을 돌려 바로 문다)",
    )
    r.add_argument(
        "--eyes",
        default="twin",
        choices=["twin", "real"],
        help="당기기 단계를 읽는 눈: real은 실물 판 프로그램처럼 걸음마다 위아래 층이 따라온 양만 읽는다 (senses.Senses)",
    )
    r.add_argument(
        "--ends",
        action="store_true",
        help="위층이 간 양을 끝면이 보이는 층만으로 읽는다 (senses.Ends): 그 눈으로 배운 값 망(extract_fit.py fit --ends)과 같이 쓴다",
    )
    r.add_argument(
        "--blind",
        type=float,
        default=0.0,
        help="도구의 표식이 안 읽혀 휨이 끝까지 비는 판의 몫 (1이면 모든 판. 12-27 실물 판의 두 번째 도구 차례가 그랬다)",
    )
    r.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("folder")
    s.add_argument("--each", action="store_true", help="시도마다 한 줄씩")
    t = sub.add_parser("traces")
    t.add_argument("drive")
    t.add_argument("--out", default=str(HERE / "arm_traces.json"))
    o = a.parse_args()
    {"run": run, "show": show, "traces": traces}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
