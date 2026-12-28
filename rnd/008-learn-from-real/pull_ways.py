"""당기는 법 가르기 (갈래 008): 같은 탑, 같은 밀기, 같은 물기에서 당기는 법만 바꿔 끝까지 해 본다.

견줌 판에서 무너진 시도는 거의 다 당길 때 무너졌다 (log 12-27). 판을 통째로 견주면 첫 시도 뒤로 탑이 갈라져, 당기는 법의 차이가 다른
일에 묻힌다. 여기서는 이미 둔 판의 기록(`extract.py run`)에서 물기를 고른 순간의 탑을 되살린다. 씨앗으로 탑의 두께와 마찰을 다시 뽑고,
블록 자세와 팔의 숨은 틀림(손 높이, 무는 자리)은 기록의 것을 쓴다. 판을 돌려 손으로 문 뒤, 그 탑의 사본마다 법 하나로 당긴다.

    python pull_ways.py run <판 폴더> [...] --out <폴더> [--most 200] [--jobs 7] [--ways rule,level,...]
    python pull_ways.py show <폴더>
    python pull_ways.py again <배운 기록의 폴더> [...] --out <폴더>   # 물기마다 실물 판 프로그램의 법으로 다시 당긴 끝을 적는다

법은 `WAYS`에 있다. `program`은 갈래 007의 실물 판 프로그램이 당기는 법이다. 지금 손짓(`extract.ACTIONS`)에 없는 것(제자리에서 낮추기, 도로
넣기, 옆으로 흔들기, 고쳐 물기, 한 번에 빼기, 무르게 쥐기)은 여기서만 해 본다: 나은 것이 나오면 손짓에 넣고 값 망이 배우게 한다. 이름 대신 값 망 파일의 길(`.../v8/q.npz`)을 적으면 그 값 망이 당긴다: 배운 당기기를 재는 잣대다.
"""

import argparse
import copy
import json
import math
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import extract as ex
import mujoco
import numpy as np
import relive as rl
import senses as sn
import tower_world as tw
from numpy.typing import NDArray
from pull_cells import NOSE_UP, REST, SHAKE, UNROLL_FROM_DEG
from tower_world import F, Slot

SWING_SPEED = 0.02
FAST_SPEED = 0.04
REGRIP_MM = 9.0
"""`regrip`: 이만큼 당길 때마다 손을 벌렸다 다시 쥔다"""


@dataclass
class Record:
    """이미 둔 판에서 물기까지 간 시도 하나."""

    seed: int
    attempt: int
    world: str
    slot: Slot
    u: F
    hidden: dict[str, float]
    before: dict[Slot, F]
    """밀기 전 블록 자세"""
    held: dict[Slot, F]
    """물기를 고른 순간의 블록 자세"""
    rows: NDArray[np.float64]
    reads: NDArray[np.float64]
    """밀기 걸음들의 참값과 읽기"""
    result: str
    """그 판에서 이 시도의 끝"""
    ends: bool
    key: str = ""
    """기록에서의 자리 (`senses.try_key`)"""


def matrix(v: F) -> F:
    """자리와 쿼터니언(w가 앞) → 4×4."""
    T = np.eye(4)
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(v[3:], dtype=np.float64))
    T[:3, :3], T[:3, 3] = out.reshape(3, 3), v[:3]
    return T


def poses_of(row: NDArray[Any]) -> dict[Slot, F]:
    """자세 한 줄(39칸) → 블록마다의 4×4. 치운 블록의 칸(쿼터니언이 0)은 뺀다."""
    return {s: matrix(row[i]) for i, s in enumerate(ex.ORDER) if np.abs(row[i, 3:]).max() > 0.5}


def records(folders: list[str]) -> list[Record]:
    """폴더들의 판에서 물기까지 간 시도들. 손이 들어갈 자리가 없던 것은 뺀다 (당기지 못했다)."""
    out: list[Record] = []
    phase = ex.COLS.index("phase")
    for folder in folders:
        for file in sorted(Path(folder).glob("part-*.npz")):
            if ".tmp" in file.name:
                continue
            with np.load(file) as z:
                rows, reads, poses, first = z["rows"], z["reads"], z["poses"], z["first"]
                meta = json.loads(str(z["meta"]))
            for m, a, b in zip(meta, first[:-1], first[1:], strict=True):
                if m.get("tap") or not m["grip"] or m["result"] in ("no-room", "broken"):
                    continue
                push = np.flatnonzero(rows[a:b, phase] == ex.PUSHING)
                if not len(push) or len(push) == b - a:
                    continue
                held = a + int(push[-1])
                out.append(
                    Record(
                        seed=int(m["seed"]),
                        attempt=int(m["attempt"]),
                        world=m["world"],
                        slot=(int(m["layer"]), int(m["place"])),
                        u=np.asarray(m["u"], dtype=np.float64),
                        hidden=dict(m["hidden"]),
                        before=poses_of(poses[a]),
                        held=poses_of(poses[held]),
                        rows=rows[a : held + 1].astype(np.float64),
                        reads=reads[a : held + 1].astype(np.float64),
                        result=m["result"],
                        ends=bool(m.get("ends")),
                    )
                )
    return out


def bites(folders: list[str]) -> list[Record]:
    """폴더들의 기록에서 물기를 고른 시도 모두 (옆에서 보고 그만둔 것도 든다. 손이 들어갈 자리가 없던 것은 뺀다): 다시 당겨 볼 것들이다.
    읽기를 적지 않은 옛 기록은 참값에서 새로 읽는다."""
    out: list[Record] = []
    action = ex.COLS.index("action")
    for file in sorted(p for f in folders for p in Path(f).rglob("part-*.npz")):
        if ".tmp" in file.name:
            continue
        with np.load(file) as z:
            cols = list(json.loads(str(z["cols"])))
            rows, poses, first = z["rows"].astype(np.float64), z["poses"], z["first"]
            meta = json.loads(str(z["meta"]))
        rows = rows[:, [cols.index(c) for c in ex.COLS]]
        for i, (m, a, b) in enumerate(zip(meta, first[:-1], first[1:], strict=True)):
            grip = np.flatnonzero(rows[a + 1 : b, action] == ex.GRIP)
            if m.get("tap") or not len(grip) or m["result"] in ("no-room", "broken"):
                continue
            if m.get("program"):  # 이미 그 법으로 당긴 판이다
                continue
            held = a + int(grip[0])  # 물기를 고르기 앞의 줄
            part = rows[a : held + 1]
            eyes = sn.Senses(
                np.random.default_rng([int(m["seed"]), int(m["attempt"]), 24]), eyes="real"
            )
            out.append(
                Record(
                    seed=int(m["seed"]),
                    attempt=int(m["attempt"]),
                    world=m["world"],
                    slot=(int(m["layer"]), int(m["place"])),
                    u=np.asarray(m["u"], dtype=np.float64),
                    hidden=dict(m["hidden"]),
                    before=poses_of(poses[a]),
                    held=poses_of(poses[held]),
                    rows=part,
                    reads=eyes.read(part, ex.COLS),
                    result=m["result"],
                    ends=bool(m.get("ends")),
                    key=sn.try_key(file, i),
                )
            )
    return out


def left(found: list[Record], out: Path, every: int = 1, at: int = 0) -> list[Record]:
    """아직 다시 당겨 보지 않은 것 (out의 `ends-*.jsonl`에 없는 것). 여럿이 나누면 먼저 나누고 한 것을 뺀다: 거꾸로 하면 누가 얼마나
    했느냐에 따라 몫이 달라져 같은 것을 둘이 당긴다."""
    done = {
        json.loads(line)["key"]
        for file in out.glob("ends-*.jsonl")
        for line in file.read_text(encoding="utf-8").splitlines()
        if line.endswith("}")  # 다른 프로세스가 쓰는 중인 줄은 아직 없는 것으로 본다
    }
    return [r for r in found[at::every] if r.key not in done]


def restored(r: Record, traces: ex.Traces) -> ex.Attempt:
    """물기를 고른 순간의 시도. 물리는 아직 없다: 판을 돌리고(`_turn`) 물면(`bite`) 생긴다."""
    t = tw.draw_real(np.random.default_rng(r.seed), rl.WORLDS[r.world][0])
    foot = np.mean([T[:2, 3] for s, T in t.poses.items() if s[0] == 1], axis=0)
    off = np.random.default_rng([r.seed, 10]).normal(0.0, ex.AXIS_OFF_MM * 1e-3, 2)
    for s in list(t.poses):
        if s in r.held:
            t.poses[s] = r.held[s]
        else:
            ex.take(t, s)
    rng = np.random.default_rng([r.seed, r.attempt, 21])
    at = object.__new__(ex.Attempt)
    at.t, at.slot, at.rng, at.world = t, r.slot, rng, r.world
    at.traces = traces
    at.table = tw.Table(axis=(float(foot[0] + off[0]), float(foot[1] + off[1])))
    _, at.contact_s, below = rl.WORLDS[r.world]
    at.layer = r.slot[0]
    at.frozen = [s for s in t.poses if s[0] < at.layer - below]
    at.arm = ex.Arm(rng, traces)
    at.up, at.u = np.array([0.0, 0.0, 1.0]), ex.flat(np.append(r.u[:2], 0.0))
    at.hidden = ex.roll_of(np.random.default_rng([r.seed, r.attempt, 27])) | dict(r.hidden)
    at.start = {s: T for s, T in r.before.items() if s not in set(at.frozen)}
    at.share = 0.0
    at.phase, at.look_first = ex.PUSHING, False
    at.rows, at.reads = [list(v) for v in r.rows], [np.array(v) for v in r.reads]
    at.k, at.pushes = len(at.rows) - 1, len(at.rows) - 1
    at.sent, at.went = at.value("sent"), at.value("went")
    at.nudge, at.grip_at, at.out, at.grip_side = 0.0, np.zeros(3), at.u, np.zeros(3)
    at.at_grip, at.blocked = {}, []
    at.over_at_grip, at.clear, at.approach = at.value("over"), 0.0, np.zeros(3)
    at.block_down = at.unstable = at.done = False
    at.result = ""
    seed = int(rng.integers(2**62))
    at.senses = sn.Senses(
        np.random.default_rng(seed),
        eyes="real",
        ends=sn.Ends(
            np.random.default_rng([seed, 1]), ex.ORDER, [s in t.poses for s in ex.ORDER], at.layer
        )
        if r.ends
        else None,
        blind=False,
    )
    at.poses, at.hands, at.speed = [], [], 0.0
    at.quarters, at.turned = 0, 0.0
    at.turn_pick = [int(rng.integers(len(traces.turn))) for _ in range(2)]
    return at


def twin_of(at: ex.Attempt) -> ex.Attempt:
    """판을 돌린 뒤, 아직 물지 않은 시도의 사본. 탑과 적은 줄과 눈을 갈라 둔다 (블록 자세는 늘 새 배열로 바뀌므로 책만 베낀다)."""
    new = copy.copy(at)
    t = at.t
    new.t = replace(t, poses=dict(t.poses), thick=dict(t.thick), top=dict(t.top), ends=dict(t.ends))
    new.rows, new.reads = [list(v) for v in at.rows], list(at.reads)
    new.poses, new.hands, new.blocked = list(at.poses), list(at.hands), []
    new.at_grip, new.senses = dict(at.at_grip), copy.deepcopy(at.senses)
    return new


# ---- 당기는 법 ----

Way = Callable[[ex.Attempt, np.random.Generator], None]
"""손짓 하나를 한다 (시도가 끝날 때까지 되부른다)"""


def follow_mm(at: ex.Attempt) -> float:
    """문 뒤로 위층이나 옆 블록이 따라온 양 (읽은 값): 규칙이 놓을지 보는 것과 같다."""
    a, r = np.asarray(at.reads), sn.READ.index
    push, pull = a[a[:, r("phase")] == ex.PUSHING], a[a[:, r("phase")] == ex.PULLING]

    def mid(part: NDArray[np.float64], col: str) -> float:
        v = part[-3:, r(col)]
        v = v[~np.isnan(v)]
        return float(np.median(v)) if len(v) else 0.0

    return max(mid(pull, c) - mid(push, c) for c in ("above", "beside"))


def stopped(at: ex.Attempt) -> bool:
    """규칙처럼, 너무 따라오면 놓는다. 놓았으면 참."""
    if follow_mm(at) <= ex.Rule().follow_stop:
        return False
    at.step(ex.RELEASE)
    return True


def rule(at: ex.Attempt, dice: np.random.Generator) -> None:
    at.step(ex.Rule()(at, dice))


def always(at: ex.Attempt, dice: np.random.Generator) -> None:
    """무엇이 따라와도 놓지 않는다."""
    at.step(ex.PULL)


def level(at: ex.Attempt, dice: np.random.Generator) -> None:
    """물 때 나온 끝이 들렸으면 손을 낮추며, 눌렸으면 높이며 당긴다: 끝이 물기 전 높이로 돌아올 때까지."""
    at.step(ex.Level()(at, dice))


def pull_by(at: ex.Attempt, mm: float, swing_mm: float = 0.0, speed: float = ex.PULL_SPEED) -> None:
    """mm만큼 당긴다. swing_mm이면 그동안 손을 옆으로 그만큼 오른쪽, 왼쪽, 가운데로 흔든다."""
    base = at.sent
    ways = (swing_mm, -swing_mm, 0.0) if swing_mm else (0.0,)
    for i, swing in enumerate(ways, start=1):
        at.sent = base + mm * i / len(ways)
        side, up = at.arm.pull(at.sent)
        to = at.out * at.sent + at.grip_side * (side + swing) + at.up * (up + at.nudge)
        at.w.move_base(at.grip_at + to * 1e-3, SWING_SPEED if swing_mm else speed)
    at.went = at.sent
    at._settle()


def swing(mm: float) -> Way:
    """3 mm마다 옆으로 ±mm 흔들며 당긴다: 옆으로 미끄러지는 동안은 당기는 쪽의 마찰이 준다."""

    def way(at: ex.Attempt, dice: np.random.Generator) -> None:
        if stopped(at):
            return
        at.k += 1
        pull_by(at, ex.PULL_MM, mm)
        at.after(ex.PULL)

    return way


def regrip(at: ex.Attempt, dice: np.random.Generator) -> None:
    """9 mm마다 손을 벌렸다 다시 쥔다: 물며 생긴 힘과 당기며 쌓인 힘을 푼다."""
    if stopped(at):
        return
    at.k += 1
    if at.sent > 0.0 and at.sent % REGRIP_MM < ex.PULL_MM / 2:
        at.w.close_to(at.clear, 0.01)
        at.w.run(0.2)
        at.w.close_to(at.hidden["width_mm"] * 1e-3, ex.CLOSE_SPEED)
        at._settle()
    pull_by(at, ex.PULL_MM)
    at.after(ex.PULL)


def fast(at: ex.Attempt, dice: np.random.Generator) -> None:
    """남은 길이를 멈추지 않고 한 번에 40 mm/s로 뺀다."""
    at.k += 1
    left = ex.FREE_MM - at.value("block") + 3.0
    pull_by(at, left if left > 0.0 else ex.PULL_MM, speed=FAST_SPEED)
    at.after(ex.PULL_FAR)


def softly(way: Way, share: float) -> Way:
    """문 뒤 손이 위아래로 버티는 단단함을 share로 줄이고 way로 당긴다 (서보 이득을 낮춘 것에 견준다)."""

    def soft(at: ex.Attempt, dice: np.random.Generator) -> None:
        j = at.w.model.joint("move/x").id
        if not hasattr(at, "firm"):
            at.firm = float(at.w.model.jnt_stiffness[j])  # type: ignore[attr-defined]
        at.w.model.jnt_stiffness[j] = at.firm * share  # type: ignore[attr-defined]
        way(at, dice)

    return soft


class Quit(ex.Program):
    """세 번 낮춰도 위층의 한 블록이 따라오면 놓는다 (실물 판 프로그램은 그냥 뺀다)."""

    def __call__(self, at: ex.Attempt, dice: np.random.Generator) -> None:
        super().__call__(at, dice)
        if self.enough and not at.done:
            at.step(ex.RELEASE)


class Shake(ex.Program):
    """둘레가 따라온 뒤부터는 옆으로 2 mm씩 흔들며 당긴다: 옆으로 미끄러지는 동안은 당기는 쪽의 마찰이 줄어, 얹힌 블록이 남을 수 있다."""

    def __call__(self, at: ex.Attempt, dice: np.random.Generator) -> None:
        if not self.tries:
            super().__call__(at, dice)
            return
        plain = at._pull

        def shaken(mm: float, dz: float) -> None:
            if mm <= 0.0:
                plain(mm, dz)
                return
            at.nudge += dz
            pull_by(at, mm, 2.0)

        at._pull = shaken  # type: ignore[method-assign]
        try:
            super().__call__(at, dice)
        finally:
            del at._pull


class Unroll(ex.Program):
    """오므리며 블록이 돈 각을 읽어 손을 그만큼 되돌리고 당긴다: 도로 넣고 다시 당길 때도 그렇게 한다. up이면 나온 끝이 그만큼 들린 데로 맞춘다."""

    def __init__(self, up: float = 0.0, ahead: bool = False, more: float = 1.0) -> None:
        super().__init__(ahead, more)
        self.up = up
        self.eyes: ex.Tilt | None = None

    def undo(self, at: ex.Attempt) -> None:
        if self.eyes is None:
            self.eyes = ex.Tilt(at.rng.spawn(1)[0])
        told = self.eyes(at)
        if abs(told - self.up) > UNROLL_FROM_DEG:
            at.roll(self.up - told)

    def __call__(self, at: ex.Attempt, dice: np.random.Generator) -> None:
        if self.around is None:
            self.undo(at)
        tries = self.tries
        super().__call__(at, dice)
        if self.tries > tries and not at.done:
            self.undo(at)


class UnrollQuit(Unroll):
    """되돌리기에, 세 번 낮춰도 위층의 한 블록이 따라오면 놓는 것을 더했다 (`Quit`)."""

    def __call__(self, at: ex.Attempt, dice: np.random.Generator) -> None:
        super().__call__(at, dice)
        if self.enough and not at.done:
            at.step(ex.RELEASE)


class Both(Unroll):
    """거기에 더해, 블록의 나온 끝이 눌려 있으면 손을 낮추지 않고 그만큼 높인다 (실물 판 프로그램은 위층이 따라오면 늘 낮춘다)."""

    def lower(self, at: ex.Attempt, mm: float) -> None:
        lift = ex.lift_mm(at.reads)
        if lift < 0.0:
            at.nudge += min(-lift, 1.0)
            return
        super().lower(at, mm)


PALM_READ = (0.1, 0.15)
"""손목 카메라로 무는 자리의 블록 높이 [mm]와 각 [°]을 손에 견줘 읽을 때의 흔들림. 같은 눈으로 꽉 문 때와 푼 때를 견주므로 치우침은 지워진다"""
FIT_MM, FIT_DEG = 0.15, 0.2
"""꽉 물어 본 자리와 이 안으로 맞으면 더 옮기지 않는다"""
MOST_UP_MM, MOST_TURN_DEG = 2.0, 5.0
"""한 번에 옮기고 돌리는 양의 끝"""
HAND_STEP = (0.25, 0.1)
"""벌린 손을 조금 옮기라고 했을 때 시킨 것과 간 것의 차 (높이 [mm], 각 [°]). 서보 한 칸이 손끝에서 0.46 mm이고, 목표에서 1.5칸 안이면 더 움직이지
않는다. 12-23 ~ 27 실물 관절 기록에서 높이를 0.1 mm 넘게 바꾼 빈손의 작은 옮기기 여덟은 0.02 ~ 0.6 mm 달랐고, 물기 앞의 맞추기 둘은 0.04, 0.09 mm였다"""
LINE_UPS = 3
"""맞을 때까지 옮겨 보는 횟수"""


def in_palm(at: ex.Attempt) -> tuple[float, float]:
    """손에 달린 눈이 보는 것: 무는 자리에서 블록의 가운데가 두 손가락의 가운데보다 높은 양 [mm]과, 블록의 나온 끝이 손에 견줘 들린 각 [°]."""
    palm = at.w.data.body("palm")
    R = np.array(palm.xmat, dtype=np.float64).reshape(3, 3)
    T = at.w.at(at.slot)
    along = T[:3, 0] * np.sign(T[:3, 0] @ at.u)
    where = T[:3, 3] + along * (tw.LENGTH / 2 - at.hidden["bite_mm"] * 1e-3)
    up = float(np.sign(R[2, 0]))
    high = float((R.T @ (where - np.array(palm.xpos)))[0]) * up * 1e3
    v = R.T @ along
    return high, math.degrees(math.atan2(v[0] * up, abs(v[1])))


class Flush:
    """먼저 꽉 물어 본다: 블록이 손가락 면에 딱 붙은 높이와 각을 손에 견줘 읽고, 풀고, 놓인 블록이 그 자리에 오도록 손을 옮기고 돌린 뒤 newton [N]으로
    다시 물어 then의 법으로 당긴다. 딱 맞는 각은 블록마다 다르고(실물 물기 다섯에서 −3.7 ~ +1.6°) 셈으로는 0.7°까지 틀린다: 그 블록에서 바로 잰다."""

    def __init__(self, then: Way, newton: float | None = 3.0) -> None:
        self.then, self.newton = then, newton
        self.fit: tuple[float, float] | None = None
        """손을 맞춘 뒤, 다시 물기 앞에 남은 어긋남 (참값: `in_palm`)"""

    def line_up(self, at: ex.Attempt) -> None:
        eyes = at.rng.spawn(1)[0]

        def read() -> tuple[float, float]:
            high, deg = in_palm(at)
            shaky = [float(eyes.normal(0.0, s)) for s in PALM_READ]
            return high + shaky[0], deg + shaky[1]

        high, deg = read()
        at.w.close_to(at.clear, 0.01)
        at._settle()
        for _ in range(LINE_UPS):
            now = read()
            up, turn = now[0] - high, now[1] - deg
            if abs(up) < FIT_MM and abs(turn) < FIT_DEG:
                break
            off = [float(eyes.normal(0.0, s)) for s in HAND_STEP]
            at.nudge += float(np.clip(up, -MOST_UP_MM, MOST_UP_MM)) + off[0]
            at._pull(0.0, 0.0)
            at.roll(float(np.clip(turn, -MOST_TURN_DEG, MOST_TURN_DEG)) + off[1])
        self.fit = in_palm(at)
        width = at.hidden["width_mm"] * 1e-3
        if self.newton is None:
            at.w.close_to(width, ex.CLOSE_SPEED)
        else:
            at.w.close_on(self.newton * at.hidden["pinch"], ex.CLOSE_SPEED, width)
        at._settle()
        at._note(ex.GRIP)

    def __call__(self, at: ex.Attempt, dice: np.random.Generator) -> None:
        if self.fit is None:
            self.line_up(at)
        self.then(at, dice)


def ruled(on: int | None = None, when: str = "let-go", base: str = "unroll") -> Way:
    """되돌리기 규칙을 배운 당기기의 손짓들로 (`pull_learn.Ruled`). on이면 규칙이 놓을 자리에서 (when: 따라오면 바로, 처음부터) 놓지 않고 그
    손짓으로 이어 간다. base는 갈라 보기의 바탕이다 (`pull_cells.BASES`)."""
    import pull_learn as pl

    return pl.Ruled(on, when, base)


WAYS: dict[str, Callable[[], Way]] = {
    "rule": lambda: rule,
    "always": lambda: always,
    "level": lambda: level,
    "program": lambda: ex.Program(),
    "program-quit": lambda: Quit(),
    "program-shake": lambda: Shake(),
    "unroll": lambda: Unroll(),
    "unroll-hand": lambda: ruled(),
    "unroll-on": lambda: ruled(base="unroll-on"),
    "unroll-shake": lambda: ruled(SHAKE),
    "shake-follow": lambda: ruled(SHAKE, "follow"),
    "shake-all": lambda: ruled(SHAKE, "always"),
    "unroll-nose": lambda: ruled(NOSE_UP),
    "unroll-rest": lambda: ruled(REST),
    "unroll-quit": lambda: UnrollQuit(),
    "unroll-up": lambda: Unroll(0.8),
    "unroll-ahead": lambda: Unroll(ahead=True),
    "unroll-more": lambda: Unroll(more=2.0),
    "flush": lambda: Flush(Unroll()),
    "flush-on": lambda: Flush(ruled(base="unroll-on")),
    "flush-firm": lambda: Flush(Unroll(), None),
    "both": lambda: Both(),
    "both-up": lambda: Both(0.8),
    "swing1": lambda: swing(1.0),
    "swing2": lambda: swing(2.0),
    "regrip": lambda: regrip,
    "fast": lambda: fast,
    "soft2": lambda: softly(rule, 1 / 2),
    "soft3": lambda: softly(rule, 1 / 3),
    "soft": lambda: softly(rule, 1 / 6),
    "level-soft3": lambda: softly(level, 1 / 3),
    "program-soft3": lambda: softly(ex.Program(), 1 / 3),
}
"""법의 이름 → 시도마다 새로 만드는 법"""
_NETS: dict[str, ex.Learned] = {}


def way_of(name: str) -> Way:
    """이름의 법. `pull=<q.npz>`나 `pull=<q.npz>#<의심>`은 당기기를 배운 값 망(`pull_learn.py`)이다. `WAYS`에 없으면 값 망 파일(q.npz)의 길이다: 그 값 망이
    손짓마다 고른다."""
    if name in WAYS:
        return WAYS[name]()
    if name.startswith("pull="):
        import pull_learn as pl

        return pl.Taught(pl.policy_of(name[5:]))
    if name not in _NETS:
        _NETS[name] = ex.Learned(name, 0.0, 0.0)
    net = _NETS[name]
    return lambda at, dice: at.step(net(at, dice))


def label(name: str) -> str:
    """표에 적을 이름: 값 망은 그 폴더의 이름이다."""
    way, at, bite = name.partition("@")
    path, sharp, doubt = way.removeprefix("pull=").partition("#")
    return (way if way in WAYS else Path(path).parent.name + sharp + doubt) + at + bite


def squaring(name: str) -> tuple[str, float, float, float | None]:
    """법의 이름에 붙은, 무는 법: `이름@문턱+맞출 기울기~힘` [°, °, N]. 물기 전에 손의 기울기를 문턱 안으로 맞추고 그 힘으로 문다. 적지 않은 것은 실물
    판 프로그램의 것이다."""
    way, _, bite = name.partition("@")
    square, _, newton = bite.partition("~")
    close, _, aim = square.partition("+")
    return (
        way,
        float(close or ex.CLOSE_DEG),
        float(aim or 0.0),
        float(newton) if newton else None,
    )


def go(job: tuple[Record, tuple[str, ...]]) -> dict[str, Any]:
    """기록 하나를 되살려 법마다 끝까지 당긴다."""
    r, ways = job
    began = time.perf_counter()
    base = restored(r, ex._TRACES[0] if ex._TRACES else ex.Traces.load())
    base._turn()
    ex.carry(base.t, base.w)
    base._turn()
    down = tw.fallen({s: r.held[s] for s in base.t.poses}, base.t.poses, r.slot)
    row: dict[str, Any] = {
        "seed": r.seed,
        "attempt": r.attempt,
        "layer": r.slot[0],
        "place": r.slot[1],
        "world": r.world,
        "was": r.result,
        "high_mm": r.hidden["high_mm"],
        "out_mm": round(float(r.rows[-1, ex.COLS.index("block")]), 2),
        "over_mm": round(float(r.rows[-1, ex.COLS.index("over")]), 2),
        "ways": {},
    }
    if down:  # 되살려 돌리는 동안 무너졌다: 당기기를 견줄 자리가 아니다
        return row | {"broke": len(down)}
    for name in ways:
        at = twin_of(base)
        at.rng = np.random.default_rng([r.seed, r.attempt, 23])  # 법마다 같은 읽기의 틀림을 쓴다
        dice = np.random.default_rng([r.seed, r.attempt, 22])
        tic = time.perf_counter()
        way_name, at.close_deg, at.aim_deg, at.pinch = squaring(name)
        at.bite()
        at._note(ex.GRIP)
        if not at.done and at.value("down") > 0:
            at._finish("fell")
        turned = 0.0 if at.result == "no-room" else at.pitch
        way = way_of(way_name)
        while not at.done:
            way(at, dice)
        last = at.rows[-1]
        col = ex.COLS.index
        row["ways"][label(name)] = {
            "result": at.result,
            "lift": round(at.at_grip.get("lift", math.nan), 3),
            "turned": round(turned, 2),
            "block": round(last[col("block")], 1),
            "over": round(last[col("over")] - at.over_at_grip, 2),
            "most": round(last[col("most")], 1),
            "down": int(last[col("down")]),
            "s": round(time.perf_counter() - tic, 1),
        }
    return row | {"s": round(time.perf_counter() - began, 1)}


def go_again(r: Record, out: str = "", name: str = "program") -> dict[str, Any] | None:
    """기록 하나의 물기를 되살려 name의 법(없으면 실물 판 프로그램의 것)으로 끝까지 당긴 끝. 그 사이에 다른 프로세스가 out에 적었으면
    None이다 (여럿이 앞뒤에서 나눠 돌 수 있다)."""
    if out and not left([r], Path(out)):
        return None
    at = restored(r, ex._TRACES[0] if ex._TRACES else ex.Traces.load())
    at._turn()
    ex.carry(at.t, at.w)
    at._turn()
    if tw.fallen({s: r.held[s] for s in at.t.poses}, at.t.poses, r.slot):
        return {
            "key": r.key,
            "result": "fell",
            "over_mm": round(at.value("over"), 2),
            "was": r.result,
        }
    way_name, at.close_deg, at.aim_deg, at.pinch = squaring(name)
    at.bite()
    if not at.done:
        at._note(ex.GRIP)
        if at.value("down") > 0:
            at._finish("fell")
    way, dice = way_of(way_name), np.random.default_rng([r.seed, r.attempt, 23])
    while not at.done:
        way(at, dice)
    return {
        "key": r.key,
        "result": at.result,
        "over_mm": round(at.value("over"), 2),
        "block_mm": round(at.value("block"), 1),
        "was": r.result,
    }


def again(o: argparse.Namespace) -> None:
    """배운 기록의 물기마다 다시 당겨, 끝을 한 줄씩 적는다 (멈췄다 같은 명령으로 잇는다)."""
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    every = bites(o.games)
    todo = left(every, out, o.every, o.at)
    if o.back:
        todo.reverse()
    print(
        f"물기를 고른 시도 {len(every)}개, 이번에 {o.way}(으)로 다시 당길 것 {len(todo)}개",
        flush=True,
    )
    began, n = time.time(), 0
    ends: Counter[str] = Counter()
    with (
        ProcessPoolExecutor(o.jobs, initializer=ex._init, initargs=(False, "real")) as pool,
        (out / f"ends-{o.tag}.jsonl").open("a", encoding="utf-8", newline="\n") as file,
    ):
        for got in pool.map(go_again, todo, [str(out)] * len(todo), [o.way] * len(todo)):
            if got is None:
                n += 1
                continue
            file.write(json.dumps(got, ensure_ascii=False) + "\n")
            file.flush()
            n += 1
            ends[f"{got['was']} → {got['result']}"] += 1
            if n % 50 == 0 or n == len(todo):
                told = ", ".join(f"{k} {v}" for k, v in ends.most_common())
                print(f"{n}/{len(todo)}, {time.time() - began:.0f} s | {told}", flush=True)


def run(o: argparse.Namespace) -> None:
    found = records(o.games)
    order = np.random.default_rng(o.seed).permutation(len(found))[o.skip :][: o.most or None]
    ways = tuple(o.ways.split(",")) if o.ways else tuple(WAYS)
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"물기까지 간 시도 {len(found)}개 가운데 {len(order)}개, 법 {', '.join(ways)}", flush=True
    )
    began, rows = time.time(), []
    with ProcessPoolExecutor(o.jobs, initializer=ex._init, initargs=(False, "real")) as pool:
        for row in pool.map(go, [(found[i], ways) for i in order]):
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == len(order):
                (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
                print(f"{len(rows)}/{len(order)}, {time.time() - began:.0f} s", flush=True)


def paired(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """한쪽만 해낸 수 둘과, 우연히 이만큼 갈릴 확률 (두 쪽 부호 검정)."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return only_a, only_b, p


def compared(folders: list[str]) -> tuple[Counter[str], dict[str, dict[str, Any]]]:
    """같은 물기(탑, 시도)에서 법마다의 끝. 여러 폴더의 같은 물기는 잇고, 모든 법이 해 본 물기만 센다. 점수는 배울 때의 것이고 (`senses.Reward`),
    `better`는 첫 법보다 나은 점수의 95 % 폭이다 (물기를 다시 뽑아 잼)."""
    by: dict[tuple[int, int], dict[str, Any]] = {}
    for f in folders:
        for r in json.loads((Path(f) / "rows.json").read_text(encoding="utf-8")):
            if r["ways"]:
                kept = by.setdefault((r["seed"], r["attempt"]), {"was": r["was"], "ways": {}})
                kept["ways"] |= r["ways"]
    names = list(dict.fromkeys(n for r in by.values() for n in r["ways"]))
    good = [r for r in by.values() if len(r["ways"]) == len(names)]
    assert good, "모든 법이 같이 해 본 물기가 없다"
    dice = np.random.default_rng(0).integers(len(good), size=(4000, len(good)))
    reward, first = sn.Reward(), names[0]
    score = {
        n: np.array([reward.end(r["ways"][n]["result"], r["ways"][n]["over"]) for r in good])
        for n in names
    }
    pulled = {n: [r["ways"][n]["result"] == "out" for r in good] for n in names}
    told = {}
    for n in names:
        got = [r["ways"][n] for r in good]
        ends = Counter(g["result"] for g in got)
        low, high = np.percentile((score[n] - score[first])[dice].mean(axis=1), [2.5, 97.5])
        dragged = [g["most"] for g in got if g["result"] == "out"]
        told[n] = {
            **{k: ends[k] for k in ("out", "fell", "let-go")},
            "rest": len(got) - ends["out"] - ends["fell"] - ends["let-go"],
            "clean": sum(x < ex.CLEAN_MM for x in dragged),
            "dragged": [float(x) for x in np.percentile(dragged or [0.0], [50, 90])],
            "score": float(score[n].mean()),
            "better": (float(low), float(high)),
            "pair": paired(pulled[n], pulled[first]),
            "s": float(np.median([g["s"] for g in got])),
        }
    return Counter(r["was"] for r in good), told


def show(o: argparse.Namespace) -> None:
    was, told = compared(o.folders)
    n, first = sum(was.values()), next(iter(told))
    print(f"같은 물기 {n}개. 그 판에서의 끝: ", end="")
    print(", ".join(f"{k} {v} ({v / n:.0%})" for k, v in was.most_common()))
    print(
        f"| 법 | 빼냄 | 깨끗이 | 무너짐 | 놓음 | 그 밖 | 뺄 때 끌린 위 블록 50·90 % [mm] | 점수 |"
        f" {first}보다 [95 %] | 빼냄의 짝 (이 법만 / {first}만, 확률) | 초 |"
    )
    print("|" + "---|" * 11)
    for name, w in told.items():
        share = [f"{w[k] / n:.0%}" for k in ("out", "clean", "fell", "let-go", "rest")]
        mm, better, pair = "{:.1f} · {:.1f}".format(*w["dragged"]), "", ""
        if name != first:
            better = "{:+.2f} ~ {:+.2f}".format(*w["better"])
            pair = "{} / {}, {:.3f}".format(*w["pair"])
        print(
            f"| {name} | {' | '.join(share)} | {mm} | {w['score']:+.3f} | {better} | {pair} | {w['s']:.1f} |"
        )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("games", nargs="+")
    r.add_argument("--out", required=True)
    r.add_argument("--most", type=int, default=0, help="되살릴 시도 수 (0이면 모두)")
    r.add_argument(
        "--skip", type=int, default=0, help="앞 판에서 이미 견준 시도 수 (이만큼 건너뛴다)"
    )
    r.add_argument("--jobs", type=int, default=7)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--ways", default="", help="쉼표로 이은 법 이름 (없으면 모두)")
    g = sub.add_parser("again")
    g.add_argument("games", nargs="+", help="값 망이 배운 기록의 폴더들")
    g.add_argument("--out", required=True)
    g.add_argument("--tag", default="pc", help="이 PC가 적는 파일의 이름 (ends-<이름>.jsonl)")
    g.add_argument("--jobs", type=int, default=6)
    g.add_argument("--way", default="program", help="당기는 법의 이름 (`way_of`, `squaring`)")
    g.add_argument("--every", type=int, default=1, help="PC 여럿이 나눌 때: 이만큼마다 하나씩")
    g.add_argument("--at", type=int, default=0, help="나눈 것 가운데 몇째인가 (0부터)")
    g.add_argument("--back", action="store_true", help="뒤에서부터 (앞에서 도는 것과 만난다)")
    s = sub.add_parser("show")
    s.add_argument("folders", nargs="+")
    o = a.parse_args()
    {"run": run, "again": again, "show": show}[o.what](o)


if __name__ == "__main__":
    main()
