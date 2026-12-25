"""거치대의 도구를 골라 쓰는 빼기 환경 (갈래 008).

`extract.py`의 시도를 그대로 쓰고 셋을 더한다:

- 시도를 시작할 때 도구를 고른다 (`TAKE`). 고르기 전에는 다른 손짓을 못 한다.
- 밀다가 물러나 다른 도구로 바꿔 같은 블록을 이어 민다 (같은 `TAKE`, 한 시도에 `SWAPS`번까지).
- 끌려 나온 위층과 옆 블록을 넓은 판으로 도로 민다 (`TUCK`). 블록이 나온 쪽에서 밀어야 해서 돌림판을 돌려 가고 온다.

도구는 물리 값으로만 다르다: 끝의 폭과 높이, 휘는 판의 두께·길이(여기서 단단함을 셈한다), 끝의 마찰, 전체 길이(옆 무름).
어느 도구가 어디에 좋은지는 적지 않는다: 물리에서 나오는 것을 배운다.

실물 밀대(`REAL`)를 고른 시도는 `extract.py`의 같은 씨앗 시도와 숫자까지 같다 (`test_tools_env.py`가 지킨다). 그래서 앞서 모은
기록도 "실물 밀대로 한 시도"로 같이 배울 수 있다.

확인 필요 (재지 않았다): PLA의 굳기 3 GPa, TPU 끝의 마찰 0.6, 판의 자리 틀림 0.7 mm, 도구를 바꾸는 데 드는 시간(벌점으로만 넣었다),
도구가 달라도 휨을 읽는 잡음이 mm로 같다고 둔 것, 굳은 도구에 넣은 팔의 무름(1.7 mm/N).

    python tools_env.py run --seeds 100 --first 6000000 --jobs 2 --who "mix|<값 망>" --out <폴더>
    python tools_env.py run --seeds 60 --first 900000 --who "q|<도구 값 망>" --out <폴더>            # 배운 고르기
    python tools_env.py run --seeds 60 --first 900000 --who "only|feeler|<도구 값 망>" --out <폴더>  # 도구 하나만
    python tools_env.py show <폴더>...
"""

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import arm_steps
import extract as ex
import numpy as np
import relive as rl
import senses as sn
import tower_world as tw
from numpy.typing import NDArray
from tower_world import F, Slot

PLA_PA = 3.0e9
"""PLA의 굳기 (확인 필요: 갈래 007의 셈과 같은 값)"""
GIVE_K = 1e3 / arm_steps.PUSH_MM_PER_N
"""팔이 미는 쪽으로 무른 정도 [N/m]. 실물 밀대는 이보다 무르고 앞서 배운 환경이 이것을 빼고 있어 그대로 두고, 팔보다 굳은 도구에만
넣는다: 빼면 도구가 팔보다 굳게 밀어 실물에 없는 힘이 난다"""
ARM_MM = 116.0
"""관절 5의 축에서 도구를 문 자리까지 [mm] (`arm_steps.SIDE_N_PER_M`: 밀대 끝까지 235 mm, 밀대 119 mm)"""


@dataclass(frozen=True)
class Spec:
    """도구 하나의 치수. 휘는 판은 나란한 두 장이고 폭은 8 mm다 (실물 밀대와 같은 틀)."""

    wide_mm: float = 8.0
    """끝의 폭 (블록의 폭 25 mm 쪽)"""
    high_mm: float = 8.0
    """끝의 높이 (블록의 두께 18 mm 쪽)"""
    leaf_mm: tuple[float, float] = (0.8, 44.0)
    """휘는 판의 (두께, 길이)"""
    stop_mm: float = 3.0
    """멈춤턱까지 휘는 양"""
    long_mm: float = 119.0
    """전체 길이"""
    rub: float | None = None
    """끝의 마찰. 없으면 블록과 같은 PLA라 탑의 마찰을 쓴다"""
    give: bool = False
    """팔의 무름을 넣는다 (`GIVE_K`)"""

    @property
    def stiffness(self) -> float:
        """미는 쪽 단단함 [N/m]: 양 끝이 물린 판 두 장, 2 E b t³ / L³."""
        t, long = self.leaf_mm[0] * 1e-3, self.leaf_mm[1] * 1e-3
        return 2 * PLA_PA * 0.008 * t**3 / long**3

    @property
    def ratio(self) -> float:
        """실물 밀대에 견준 단단함. 탑마다 흩는 도구 단단함(`Tower.spring`)에 곱한다."""
        return self.stiffness / Spec().stiffness

    @property
    def side(self) -> float:
        """실물 밀대에 견준 옆·위 단단함: 팔 관절의 비틀림이라 길이의 제곱으로 무르다."""
        return ((ARM_MM + Spec().long_mm) / (ARM_MM + self.long_mm)) ** 2


REAL = "real"
TOOLS: dict[str, Spec] = {
    REAL: Spec(),
    "feeler": Spec(leaf_mm=(0.8, 60.0), stop_mm=5.0, long_mm=135.0),
    "stiff": Spec(leaf_mm=(1.2, 30.0), stop_mm=1.0, give=True),
    "wide": Spec(wide_mm=22.0),
    "grippy": Spec(rub=0.6),
}
"""거치대의 도구. 실물 밀대(`REAL`)에서 물리 값을 하나씩만 바꿨다: 무엇 때문에 달라졌는지 갈라 보려는 것이다"""
LABEL = {
    REAL: "실물 밀대",
    "feeler": "무른 더듬이",
    "stiff": "굳은 밀대",
    "wide": "넓은 끝",
    "grippy": "안 미끄러지는 끝",
    "none": "고르기 전에 끝남",
}
PLATE = Spec(wide_mm=60.0, high_mm=14.0, leaf_mm=(1.2, 30.0), stop_mm=1.0, give=True)
"""되미는 판. 고르는 도구가 아니라 `TUCK` 손짓이 쓴다"""
PLATE_OFF_MM, PLATE_CLEAR_MM, PLATE_GAP_MM = 0.7, 1.5, 3.0
"""판을 세우는 자리의 틀림(표준편차), 민 블록과 판 사이의 틈, 되밀 면 앞에서 떠나는 거리"""
TUCK_FROM_MM, SEEN_MM = 1.0, 0.5
"""이보다 많이 나온 것만 되민다. 나온 양은 이만큼(표준편차) 틀리게 읽는다 (확인 필요)"""

CHOOSING = 3
"""단계: 도구 고르기 (`senses`의 밀기 0, 당기기 1, 옆에서 보기 2 다음)"""
TUCK = len(ex.ACTIONS)
TAKE = {name: TUCK + 1 + i for i, name in enumerate(TOOLS)}
ACTIONS = TUCK + 1 + len(TOOLS)
NAMES = (*ex.ACTIONS, "되밀기", *(f"{LABEL[n]} 들기" for n in TOOLS))
SWAPS, TUCKS = 2, 2
SWAP_COST, TUCK_COST = -0.05, -0.05
"""바꾸기와 되밀기의 벌점: 결정 하나(-0.005)의 열 배다. 걸리는 시간으로 어림했다 (확인 필요)"""


# ---- 물리 ----


@dataclass(frozen=True)
class Stick(tw.Tool):
    spec: Spec = Spec()


class ToolWorld(tw.World):
    """`tower_world.World`에 치수가 다른 도구를 넣은 것."""

    @staticmethod
    def _tool(tool: tw.Tool, spring: float, mu: float) -> list[str]:
        assert isinstance(tool, Stick)
        s = tool.spec
        text = "\n".join(tw.World._tool(tool, spring * s.ratio, mu))

        def put(old: str, new: str) -> None:
            nonlocal text
            assert text.count(old) == 1, old
            text = text.replace(old, new)

        half = (tw.TIP, s.wide_mm / 2e3, s.high_mm / 2e3)
        put(f'size="{tw._f((tw.TIP,) * 3)}"', f'size="{tw._f(half)}"')
        stop = s.stop_mm * 1e-3
        put(f'range="{-tw.STOP:.6g} {tw.STOP:.6g}"', f'range="{-stop:.6g} {stop:.6g}"')
        if s.rub is not None:
            # 블록 윗면 조각은 제 마찰을 앞세운다 (priority 1): 끝의 마찰이 쓰이게 한 단계 더 앞세운다
            put(
                f'friction="{mu:.6g} 0.005 0.0001" rgba="0.2',
                f'friction="{s.rub:.6g} 0.005 0.0001" priority="2" rgba="0.2',
            )
        return text.split("\n")

    def _set_base(self, to: F) -> None:
        super()._set_base(to)
        if isinstance(self.tool, Stick) and self.tool.give_k is None:
            u = float(self._frame[:, 0] @ (to - self._home))
            stop = self.tool.spec.stop_mm * 1e-3
            self.model.jnt_range[self._lead[0]] = (u - stop, u + stop)


# ---- 시도 하나 ----


def pose_row(t: tw.Tower) -> NDArray[np.float32]:
    """탑의 지금 자세를 기록의 한 줄(39칸)로. 치운 블록은 0이다."""
    out = np.zeros((len(ex.ORDER), 7), np.float32)
    for i, s in enumerate(ex.ORDER):
        if s in t.poses:
            out[i, :3], out[i, 3:] = t.poses[s][:3, 3], tw.quat(t.poses[s][:3, :3])
    return out


SCENE = 7


def scene_of(pose: NDArray[np.float32], slot: Slot, u: F) -> F:
    """손대기 전에 카메라로 보이는 탑의 꼴: 옆 블록이 남은 몫, 위층과 아래층의 남은 몫, 빠진 블록 수, 옆 블록이 가장 많이 나온 양,
    위층이 밀려 있는 양, 이 블록이 이미 나와 있는 양 (미는 쪽으로, 탑의 밑 네 층에 견준다)."""
    at = {s: pose[i, :3].astype(np.float64) for i, s in enumerate(ex.ORDER) if pose[i].any()}
    layer = slot[0]
    foot = np.mean([p for s, p in at.items() if s[0] <= 4], axis=0)

    def out(s: Slot) -> float:
        return float((at[s] - foot) @ u) * 1e3

    beside = [s for s in at if s[0] == layer and s != slot]
    above = [s for s in at if s[0] == layer + 1]
    below = [s for s in at if s[0] == layer - 1]
    shift = float(np.mean([out(s) for s in above])) if len(above) == 3 else 0.0
    return np.array(
        [
            len(beside) / 2,
            len(above) / 3,
            len(below) / 3,
            (len(ex.ORDER) - len(at)) / 5,
            np.clip(max((out(s) for s in beside), default=0.0) / 10, -3, 3),
            np.clip(shift / 5, -3, 3),
            np.clip(out(slot) / 10, -3, 3) if slot in at else 0.0,
        ]
    )


class ToolAttempt(ex.Attempt):
    """도구를 고르고, 밀다가 바꾸고, 끌려 나온 것을 되밀 수 있는 시도."""

    w: tw.World
    tool = "none"
    swaps, tucks, since = 0, 0, 0
    """바꾼 횟수, 되민 횟수, 지금 도구로 민 걸음 수"""

    def __init__(
        self,
        t: tw.Tower,
        slot: Slot,
        sign: float,
        rng: np.random.Generator,
        world: str,
        traces: ex.Traces,
        axis: tuple[float, float] = (0.0, 0.0),
        *,
        spare: np.random.Generator,
    ) -> None:
        """spare는 도구를 바꾸거나 되밀 때의 난수다. rng와 갈라 두어, 무엇을 고르든 뒤 시도의 블록과 틀림이 같다."""
        self.spare, self.tools = spare, []
        self.before = 0
        """앞서 든 도구들로 민 걸음 수 (`pushes`는 팔의 틀림 토막에서의 자리라 도구를 바꾸면 0부터 다시 센다)"""
        self.log: list[dict[str, Any]] = []
        super().__init__(t, slot, sign, rng, world, traces, axis)
        self.scene = scene_of(self.poses[0], slot, self.u)
        if self.done:
            return
        self._first = (self.rows.pop(), self.reads.pop(), self.poses.pop(), self.hands.pop())
        self.phase = CHOOSING
        row: dict[str, float] = {c: 0.0 for c in ex.COLS}
        row.update(phase=float(CHOOSING), action=-1.0, mask=float(self._bits()))
        self.rows.append([row[c] for c in ex.COLS])
        read = np.zeros(len(sn.READ))
        read[sn.READ.index("phase")] = CHOOSING
        self.reads.append(read)
        self.poses.append(self._first[2])
        self.hands.append(np.zeros(7, np.float32))

    @property
    def acts(self) -> list[int]:
        c = ex.COLS.index("action")
        return [int(r[c]) for r in self.rows]

    def _bits(self) -> int:
        return sum(1 << i for i, ok in enumerate(self.mask()) if ok)

    def mask(self) -> NDArray[np.bool_]:
        m = np.zeros(ACTIONS, dtype=np.bool_)
        if self.done:
            return m
        if self.phase == CHOOSING:
            m[list(TAKE.values())] = True
            return m
        m[: len(ex.ACTIONS)] = super().mask()
        if self.phase == ex.PUSHING and self.tool in TAKE:
            # 도구를 막 들었을 때는 바꾸지 않는다: 두 걸음은 밀어 봐야 새로 아는 것이 있다
            if self.swaps < SWAPS and self.since >= 2:
                m[list(TAKE.values())] = True
                m[TAKE[self.tool]] = False
            m[TUCK] = self.tucks < TUCKS and self.since >= 2
        elif self.phase == ex.LOOKING:
            m[TUCK] = self.tucks < TUCKS
        return m

    def step(self, action: int) -> None:
        if action < TUCK:
            if action in (ex.PUSH1, ex.PUSH4):
                self.since += 1
            super().step(action)
            return
        assert not self.done and self.mask()[action], (action, self.phase)
        if self.phase == CHOOSING:
            self._take_first(action)
            return
        self.k += 1
        if action == TUCK:
            self._tuck()
        else:
            self.swaps += 1
            self._withdraw()
            self._hold(list(TAKE)[action - TUCK - 1])
        if not np.isfinite(self.w.data.qpos).all():
            self.done, self.result = True, "broken"
            return
        self._note(action)
        if self.phase == ex.LOOKING:
            self.over_at_grip = self.value("over")
        if self.value("down") > 0:
            self._finish("fell")
        elif self._dropped():
            self._finish("dropped")
        elif self.k >= ex.MOST_DECISIONS:
            self._finish("timeout")

    def _take_first(self, action: int) -> None:
        self.tool = list(TAKE)[action - TUCK - 1]
        self.tools.append(self.tool)
        self.phase = ex.PUSHING
        if self.tool == REAL:
            row, read, pose, hand = self._first
            row[ex.COLS.index("action")] = float(action)
            row[ex.COLS.index("mask")] = float(self._bits())
            self.rows.append(row)
            self.reads.append(read)
            self.poses.append(pose)
            self.hands.append(hand)
            return
        # 같은 자리에 도구만 바꿔 놓고 다시 가라앉힌다 (탑의 자세는 아직 옮겨 적지 않아 처음 그대로다)
        old = self.w.tool
        assert old is not None
        self.w = self._world(TOOLS[self.tool], old.face, old.axis, old.gap)
        self.home = self.w.where.copy()
        self.w.run(rl.SETTLE_S)
        self.start = self.w.snapshot()
        self._note(action)

    def _world(self, spec: Spec, face: F, axis: F, gap: float) -> ToolWorld:
        return ToolWorld(
            self.t,
            frozen=self.frozen,
            tool=Stick(
                face=face,
                axis=axis,
                gap=gap,
                side_k=rl.ARMS["side"][1] * spec.side,
                damping=rl.ARMS["side"][2],
                give_k=GIVE_K if spec.give else None,
                spec=spec,
            ),
            contact_s=self.contact_s,
        )

    def _withdraw(self) -> None:
        """도구를 곧게 물린다: 끝이 블록을 끌고 나오면 그것도 물리대로다."""
        self.w.move_base(self.w.where - self.axis * 0.015, 0.01)
        self.w.run(0.2)
        ex.carry(self.t, self.w)

    def _hold(self, name: str) -> None:
        """도구를 들고 블록의 지금 끝면 앞에 다시 선다. 자리의 틀림과 팔의 틀림은 새로 뽑는다."""
        rng = self.spare
        T = self.t.poses[self.slot]
        ahead = ex.flat(T[:3, 0] * np.sign(T[:3, 0] @ self.u))
        self.axis = tw.rotz(np.radians(float(rng.normal(0.0, 1.0)))) @ ahead
        left = np.cross(self.up, self.axis)
        face = T[:3, 3] - ahead * tw.LENGTH / 2
        off = rng.normal(0.0, (1.0, 0.4))
        gap = float(np.clip(ex.START_MM + rng.normal(0.0, 1.0), 0.5, 6.0))
        face = face + (left * off[0] + self.up * off[1]) * 1e-3
        self.w = self._world(TOOLS[name], face, self.axis, gap * 1e-3)
        gone = float((T[:3, 3] - self.start[self.slot][:3, 3]) @ self.u) * 1e3
        self.sent = self.went = max(0.0, gone)
        self.home = self.w.where - self.axis * self.sent * 1e-3
        self.arm = ex.Arm(rng, self.traces)
        self.before += self.pushes
        self.pushes, self.since = 0, 0
        self.tool = name
        self.tools.append(name)
        self.w.run(0.2)

    # ---- 되밀기 ----

    def _tuck(self) -> None:
        """끌려 나온 위층과 옆 블록을 블록이 나온 쪽에서 넓은 판으로 도로 민다. 밀던 중이면 도구를 물렸다가 다시 든다."""
        pushing = self.phase == ex.PUSHING
        self.tucks += 1
        if pushing:
            self._withdraw()
        else:
            ex.carry(self.t, self.w)
        way = 2 if pushing else 1
        for _ in range(way):
            self._turn()
        layer, place = self.slot
        pushed = [self._back([s for s in self.t.poses if s[0] == layer + 1], None)]
        for sides in ([-1], [1]) if place == 0 else ([i for i in (-1, 0, 1) if i != place],):
            pushed.append(
                self._back([s for s in self.t.poses if s[0] == layer and s[1] in sides], sides[0])
            )
        self.log.append({"at": len(self.rows), "pushed_mm": pushed})
        for _ in range(way):
            self._turn()
        if pushing:
            self._hold(self.tool)
        else:
            self.phase = ex.LOOKING

    def _back(self, slots: list[Slot], side: int | None) -> float:
        """slots의 앞면을 처음 자리까지 되민다. side를 주면 민 블록 옆을 비켜 선다. 민 거리 [mm]를 돌려준다."""
        slots = [s for s in slots if s in self.start]
        if not slots:
            return 0.0
        u, left, rng = self.u, np.cross(self.up, self.u), self.spare

        def reach(T: F) -> float:
            half = abs(T[:3, 0] @ u) * tw.LENGTH / 2 + abs(T[:3, 1] @ u) * tw.WIDTH / 2
            return float(T[:3, 3] @ u + half)

        poses = self.t.poses
        front = max(reach(poses[s]) for s in slots)
        goal = max(reach(self.start[s]) for s in slots)
        if (front - goal) * 1e3 + rng.normal(0.0, SEEN_MM) < TUCK_FROM_MM:
            return 0.0
        across = float(np.mean([poses[s][:3, 3] @ left for s in slots]))
        if side is not None:
            mine = float(poses[self.slot][:3, 3] @ left)
            away = np.sign(across - mine)
            across = mine + away * (tw.WIDTH / 2 + (PLATE_CLEAR_MM + PLATE.wide_mm / 2) * 1e-3)
        high = float(np.mean([poses[s][2, 3] for s in slots]))
        off = rng.normal(0.0, (PLATE_OFF_MM, PLATE_OFF_MM, 0.4)) * 1e-3
        face = u * front + left * (across + off[1]) + self.up * (high + off[2])
        w = self._world(PLATE, face, -u, PLATE_GAP_MM * 1e-3)
        far = front - goal + off[0]
        w.run(0.1)
        w.move_base(w.where - u * (PLATE_GAP_MM * 1e-3 + far), ex.PULL_SPEED)
        w.run(0.3)
        w.move_base(w.where + u * 0.015, 0.02)
        w.run(0.2)
        self.w = w
        ex.carry(self.t, w)
        return round(float(far) * 1e3, 2)

    def pack(self) -> dict[str, Any]:
        out = super().pack()
        out["meta"].update(
            pushes=self.before + self.pushes,
            tool=self.tools[0] if self.tools else "none",
            tools=list(self.tools),
            tucks=self.log,
            scene=[round(float(v), 4) for v in self.scene],
        )
        return out


# ---- 정책이 보는 칸 ----

FORCE = sn.SIZE + 1 + len(TOOLS)
"""지금 도구의 힘 칸이 시작하는 자리"""
SIZE = FORCE + 7 + SCENE
_RATIO = np.array([s.ratio for s in TOOLS.values()])


def features(
    reads: F, acts: list[int] | NDArray[np.int64], layer: int, place: int, scene: F
) -> NDArray[np.float32]:
    """`senses.features`의 44칸 뒤에: 고르는 중인가, 든 도구, 힘(휨 × 단단함: 지금, 네 걸음 평균, 가장 큼, 앞 도구에서 가장 큼), 이 도구로
    민 걸음 수, 바꾼 횟수, 되민 횟수, 탑의 꼴(`scene_of`). acts는 줄마다 그 줄을 낳은 손짓이다."""
    a, act = np.asarray(reads, dtype=np.float64), np.asarray(acts)
    phase = a[:, sn.READ.index("phase")]
    if phase[-1] == CHOOSING:
        base = np.zeros(sn.SIZE, dtype=np.float32)
        base[21], base[22] = layer / 13.0, 1.0 if place == 0 else 0.0
        return np.concatenate([base, [1.0], np.zeros(SIZE - sn.SIZE - 1 - SCENE), scene]).astype(
            np.float32
        )
    base = sn.features(a[phase != CHOOSING], layer, place)
    took = np.flatnonzero(act > TUCK)
    held = int(act[took[-1]]) - TUCK - 1
    which = np.repeat(act[took] - TUCK - 1, np.diff(np.append(took, len(a))))
    flex = np.nan_to_num(a[took[0] :, sn.READ.index("flex")], nan=0.0) * _RATIO[which]
    push = phase[took[0] :] == ex.PUSHING
    first = int(took[-1] - took[0])
    now = flex[first:][push[first:]]
    was = flex[:first][push[:first]]
    one = np.zeros(len(TOOLS))
    one[held] = 1.0
    extra = [
        now[-1] if len(now) else 0.0,
        now[-4:].mean() if len(now) else 0.0,
        now.max() if len(now) else 0.0,
        was.max() if len(was) else 0.0,
        len(now) / 20.0,
        float(len(took) - 1),
        float((act == TUCK).sum()),
    ]
    return np.concatenate([base, [0.0], one, extra, scene]).astype(np.float32)


# ---- 고르는 쪽 ----


class Picker:
    """도구까지 고르는 값 망. only를 주면 그 도구 하나만 쓰고 바꾸지도 되밀지도 않는다 (견줄 바탕).

    no_tuck이면 도구는 고르되 되밀지 않는다: 도구 고르기와 되밀기의 몫을 가른다."""

    def __init__(self, path: str, eps: float = 0.0, only: str = "", no_tuck: bool = False) -> None:
        self.policy, self.only, self.no_tuck = sn.QPolicy(path, eps), only, no_tuck

    def allowed(self, at: ToolAttempt) -> NDArray[np.bool_]:
        m = at.mask()
        if self.only:
            m[TUCK:] = False
            if at.phase == CHOOSING:
                m[TAKE[self.only]] = True
        if self.no_tuck:
            m[TUCK] = False
        return m

    def __call__(self, at: ToolAttempt, rng: np.random.Generator) -> int:
        m = self.allowed(at)
        if at.phase == CHOOSING and self.only:
            return TAKE[self.only]
        x = features(np.asarray(at.reads), at.acts, at.layer, at.slot[1], at.scene)
        return self.policy.pick(x, m, rng)


class Old:
    """도구를 모르는 앞선 값 망(44칸, 손짓 아홉)으로 손짓을 고른다: 도구는 늘 name이다.

    그 망은 실물 밀대의 휨을 배웠다. 더 무른 도구의 휨은 같은 힘의 실물 밀대 휨으로 고쳐 넣는다. 굳은 도구는 고치지 않는다: 읽는
    잡음까지 열 배가 되어 늘 빡빡한 블록으로 보인다."""

    def __init__(self, path: str, eps: float = 0.0, name: str = REAL) -> None:
        self.policy, self.name = sn.QPolicy(path, eps), name

    def __call__(self, at: ToolAttempt, rng: np.random.Generator) -> int:
        if at.phase == CHOOSING:
            return TAKE[self.name]
        ex.same_eyes(self.policy, at)
        reads = np.array(at.reads)[1:]
        reads[:, sn.READ.index("flex")] *= min(1.0, TOOLS[at.tool].ratio)
        x = sn.features(reads, at.layer, at.slot[1])
        return self.policy.pick(x, at.mask()[:TUCK], rng)


class Mix:
    """기록을 모으는 쪽: 도구는 고르게 뽑고, 손짓은 시도마다 새 버릇(`extract.Habit`)이나 앞선 값 망이 고른다.

    도구를 바꾸고 되미는 때도 시도마다 다른 몫으로 아무 때나 넣는다: 언제가 좋은지는 기록에서 배운다."""

    def __init__(self, old: Old | Picker, rng: np.random.Generator, habit: float = 0.4) -> None:
        self.tool = str(rng.choice(list(TOOLS)))
        self.habit = ex.Habit.draw(rng) if rng.random() < habit else None
        self.old = old
        self.swap = float(rng.choice((0.0, 0.0, 0.05, 0.15)))
        """미는 걸음마다 도구를 바꾸는 몫"""
        self.tuck = float(rng.choice((0.0, 0.3, 0.8)))
        """위층이나 옆 블록이 끌려 나온 것이 옆에서 보일 때 되미는 몫 (미는 중에는 그 4분의 1)"""

    def __call__(self, at: ToolAttempt, rng: np.random.Generator) -> int:
        m = at.mask()
        if at.phase == CHOOSING:
            return TAKE[self.tool]
        if at.phase == ex.PUSHING and rng.random() < self.swap:
            if len(can := np.flatnonzero(m[TUCK + 1 :])):
                return TUCK + 1 + int(rng.choice(can))
        drag = max(at.value("over"), at.value("beside"))
        if m[TUCK] and drag > 1.5:
            if rng.random() < self.tuck * (1.0 if at.phase == ex.LOOKING else 0.25):
                return TUCK
        return (self.habit or self.old)(at, rng)


class Pair:
    """같은 탑의 같은 블록을 도구만 바꿔 밀어 보는 쪽: 도구를 정해 주고 바꾸지 않는다. 열에 셋은 무슨 일이 있어도 끝까지 간다."""

    def __init__(self, tool: str, old: Old, rng: np.random.Generator) -> None:
        self.tool = tool
        self.hand = ex.Rule(careful=False) if rng.random() < 0.3 else old
        self.tuck = float(rng.random() < 0.5)

    def __call__(self, at: ToolAttempt, rng: np.random.Generator) -> int:
        if at.phase == CHOOSING:
            return TAKE[self.tool]
        drag = max(at.value("over"), at.value("beside"))
        if at.phase == ex.LOOKING and self.tuck and at.mask()[TUCK] and drag > 1.5:
            return TUCK
        return self.hand(at, rng)


_NETS: dict[str, Any] = {}


def chooser(spec: str, rng: np.random.Generator) -> Any:
    """고르는 쪽을 이름으로: mix|<앞선 값 망>, mixq|<도구 값 망>|<아무거나 고르는 몫> (둘 다 처음 도구는 고르게 뽑는다), old|<앞선 값 망>[|<도구>], q|<도구 값 망>[|<아무거나 고르는 몫>],
    only|<도구>|<도구 값 망>, notuck|<도구 값 망>, pair|<도구>|<앞선 값 망>."""
    kind, *rest = spec.split("|")
    if spec not in _NETS:
        _NETS[spec] = {
            "mix": lambda: Old(rest[0], 0.1),
            "pair": lambda: Old(rest[1], 0.05, rest[0]),
            "mixq": lambda: Picker(rest[0], float(rest[1])),
            "old": lambda: Old(rest[0], 0.0, (rest[1:] or [REAL])[0]),
            "q": lambda: Picker(rest[0], float((rest[1:] or ["0"])[0])),
            "only": lambda: Picker(rest[1], 0.0, rest[0]),
            "notuck": lambda: Picker(rest[0], 0.0, "", True),
        }[kind]()
    if kind == "pair":
        return Pair(rest[0], _NETS[spec], rng)
    if kind in ("mix", "mixq"):
        return Mix(_NETS[spec], rng, 0.4 if kind == "mix" else 0.15)
    return _NETS[spec]


# ---- 판 ----


def play(job: tuple[int, int, str]) -> dict[str, Any]:
    """판 하나. 탑, 블록, 팔의 틀림을 뽑는 차례는 `extract.play`와 같다: 같은 씨앗이면 첫 시도의 탑과 블록이 같다."""
    seed, tries, who = job
    began = time.perf_counter()
    rng, dice = np.random.default_rng([seed, 8]), np.random.default_rng([seed, 9])
    names, shares = zip(*ex.WORLD_MIX, strict=True)
    world = str(rng.choice(names, p=np.asarray(shares) / sum(shares)))
    t = tw.draw_real(np.random.default_rng(seed), rl.WORLDS[world][0])
    traces = ex._TRACES[0] if ex._TRACES else ex.Traces.load()
    foot = np.mean([T[:2, 3] for s, T in t.poses.items() if s[0] == 1], axis=0)
    off = np.random.default_rng([seed, 10]).normal(0.0, ex.AXIS_OFF_MM * 1e-3, 2)
    axis = (float(foot[0] + off[0]), float(foot[1] + off[1]))
    attempts: list[dict[str, Any]] = []
    for n in range(tries):
        spots = ex.candidates(t)
        if not spots:
            break
        slot = spots[int(rng.integers(len(spots)))]
        sign = float(rng.choice((-1.0, 1.0)))
        tic = time.perf_counter()
        at = ToolAttempt(
            t, slot, sign, rng, world, traces, axis, spare=np.random.default_rng([seed, n, 11])
        )
        choose = chooser(who, dice)
        while not at.done:
            at.step(choose(at, dice))
        got = at.pack()
        got["meta"].update(seed=seed, attempt=n, who=who.split("|")[0], habit={})
        if isinstance(choose, Pair):
            got["meta"]["habit"] = {
                "always": isinstance(choose.hand, ex.Rule),
                "tuck": choose.tuck,
            }
        if isinstance(choose, Mix):
            got["meta"]["habit"] = {
                **(asdict(choose.habit) if choose.habit else {}),
                "swap": choose.swap,
                "tuck": choose.tuck,
            }
        got["meta"]["cpu_s"] = round(time.perf_counter() - tic, 1)
        attempts.append(got)
        if at.result in ("fell", "broken"):
            break
    return {"seed": seed, "attempts": attempts, "cpu_s": round(time.perf_counter() - began, 1)}


def run(o: argparse.Namespace) -> None:
    """`extract.run`과 같은 꼴의 조각을 쓴다."""
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(o.first, o.first + o.seeds))
    began = time.time()
    with ProcessPoolExecutor(o.jobs, initializer=ex._init) as pool:
        for a in range(0, len(seeds), o.chunk):
            part = out / f"part-{seeds[a]:07d}.npz"
            if part.exists():
                continue
            jobs = [(s, o.tries, o.who) for s in seeds[a : a + o.chunk]]
            tries = [at for g in pool.map(play, jobs, chunksize=1) for at in g["attempts"]]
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
                cols=json.dumps(ex.COLS),
            )
            tmp.replace(part)
            print(
                f"{min(a + o.chunk, len(seeds))}/{len(seeds)} 판, 시도 {len(tries)}, 걸음 {first[-1]},"
                f" {time.time() - began:.0f} s",
                flush=True,
            )


def tally(folder: str | Path, first: int = 0, last: int = 10**9) -> dict[str, Any]:
    """폴더의 판을 센다 (씨앗 first ~ last). 같은 씨앗 묶음으로 견주려고 판마다의 결과도 돌려준다."""
    meta = [m for m in ex.load(folder)["meta"] if first <= m["seed"] <= last]
    games = sorted({m["seed"] for m in meta})
    down = {m["seed"] for m in meta if m["result"] == "fell"}
    outs = {s: sum(m["seed"] == s and m["result"] == "out" for m in meta) for s in games}
    score = [sn.Reward().end(m["result"], m["over_mm"]) for m in meta]
    return {
        "games": len(games),
        "attempts": len(meta),
        "goal": sum(outs[s] >= 2 and s not in down for s in games),
        "fell": len(down),
        "outs": sum(outs.values()),
        "clean": sum(m["result"] == "out" and m["most_mm"] < ex.CLEAN_MM for m in meta),
        "score": float(np.mean(score)),
        "results": dict(Counter(m["result"] for m in meta)),
        "per": {s: (outs[s], s in down) for s in games},
        "meta": meta,
    }


def show(o: argparse.Namespace) -> None:
    print(
        "| 폴더 | 판 | 선 채 둘 넘게 뺀 판 | 떨어져 끝난 판 | 빼냄 (깨끗이) | 시도 | 시도 점수 | 끝 |"
    )
    print("|---|---|---|---|---|---|---|---|")
    books = {f: tally(f, o.first, o.last) for f in o.folders}
    for f, b in books.items():
        ends = ", ".join(f"{ex.RESULTS[k]} {v}" for k, v in Counter(b["results"]).most_common())
        print(
            f"| {Path(f).name} | {b['games']} | {b['goal']} ({b['goal'] / b['games']:.0%}) | {b['fell']}"
            f" ({b['fell'] / b['games']:.0%}) | {b['outs']} ({b['clean']}) | {b['attempts']} |"
            f" {b['score']:+.3f} | {ends} |"
        )
    head, *others = books
    for f in others:
        # 같은 탑끼리 짝지은 차: 탑을 다시 뽑아(부트스트랩) 잡음의 크기를 같이 적는다
        same = sorted(set(books[head]["per"]) & set(books[f]["per"]))
        if not same:
            continue
        diff = np.array(
            [
                [
                    float((a[0] >= 2 and not a[1]) - (b[0] >= 2 and not b[1])),
                    float(a[1]) - float(b[1]),
                    a[0] - b[0],
                ]
                for a, b in ((books[head]["per"][s], books[f]["per"][s]) for s in same)
            ]
        )
        draws = np.random.default_rng(0).integers(0, len(same), (4000, len(same)))
        low, high = np.quantile(diff[draws].sum(axis=1), (0.025, 0.975), axis=0)
        print(
            f"\n{Path(head).name} − {Path(f).name} (같은 탑 {len(same)}개, 95 % 구간): "
            + ", ".join(
                f"{k} {v:+.0f} ({a:+.0f} ~ {b:+.0f})"
                for k, v, a, b in zip(
                    ("선 채 둘 넘게", "떨어짐", "빼냄"), diff.sum(axis=0), low, high, strict=True
                )
            )
        )
    for f, b in books.items():
        chosen = [m for m in b["meta"] if m.get("tools")]
        swapped = Counter(
            f"{LABEL[x]}→{LABEL[y]}"
            for m in chosen
            for x, y in zip(m["tools"], m["tools"][1:], strict=False)
            if x != y
        )
        tucked = [m for m in chosen if m["tucks"]]
        print(
            f"\n{Path(f).name}: 처음 든 도구 "
            + ", ".join(
                f"{LABEL[k]} {v}" for k, v in Counter(m["tool"] for m in chosen).most_common()
            )
            + f" | 바꿈 {dict(swapped)} | 되민 시도 {len(tucked)}"
            + f" ({dict(Counter(ex.RESULTS[m['result']] for m in tucked))})"
        )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--first", type=int, default=6000000)
    r.add_argument("--jobs", type=int, default=2)
    r.add_argument("--chunk", type=int, default=20)
    r.add_argument("--tries", type=int, default=5)
    r.add_argument("--who", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("folders", nargs="+")
    s.add_argument("--first", type=int, default=0)
    s.add_argument("--last", type=int, default=10**9)
    o = a.parse_args()
    {"run": run, "show": show}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
