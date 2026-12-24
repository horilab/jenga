"""밀대 밑동을 시킨 자리가 아니라 실물 팔이 가는 자리로 보낸다 (갈래 008, 12-23 실물 밀기 여섯에서 찾은 원인으로).

실물 기록(100 Hz 관절 각)에서 걸음 끝의 어긋남은 관절마다 거의 모두 ±1.5칸 안이다 (한 칸 0.088°). 까닭은 서보가 아니라 로봇
컨트롤러의 처짐 보정이다: 읽은 각이 목표에서 1.5칸 안이면 더 밀지 않는다 (horibot `runloop.rs`의 `SAG_DEADBAND_STEPS`). 그래서
모형은 관절마다 이 규칙 하나다.

- 새 목표에서 1.5칸 넘게 벗어난 관절은 움직여 1.5칸 안의 어느 칸에 선다 (칸은 정수라 고를 수 있는 자리가 셋쯤이다).
- 어깨와 팔꿈치(관절 2, 3)는 앞 걸음의 어긋남을 거의 그대로 지니고 간다 (잰 것. 풀이: 무게를 버티는 보정이 불감대 안에서 그대로다).
  관절 4는 걸음마다 새로 선다 (관절 1과 5는 그 사이다).
- 1.5칸 안인 관절은 대개 가만히 있고, 가끔 따라간다. 1 mm에 반 칸도 안 도는 관절은 몇 걸음 서 있다가 한 번에 두세 칸 뛴다.
- 관절 어긋남을 팔의 기구학으로 밀대 끝에 옮긴다. 옆과 위아래 흔들림은 따로 넣지 않아도 여기서 나온다.
- 관절 3은 버팀 토크가 0에 가까운 자세에서 떤다 (여섯 밀기 가운데 둘의 일부). 떠는 동안은 그 자리에서 사인으로 오간다.

자리는 휘지 않은 밀대의 끝이고, 실물 기록의 `at_mm`과 같은 뜻이다 (관절 각을 기구학에 넣은 값이다. 카메라로 본 값이 아니다).
앞으로만 밀 때의 모형이다: 되돌아올 때의 헐거움은 재지 못해 넣지 않았다 (확인 필요).
서보 센서 뒤의 무름은 여기에 없다: `SIDE_N_PER_M`, `PUSH_MM_PER_N`에 따로 적었고, 트윈에서는 용수철로 넣어야 한다.

    walk = Arm(POSES["12"]).walk(np.arange(-3, 20) * 1e-3, rng)    # (걸음, 3) [m]: 미는 쪽, 옆, 위
    python arm_steps.py <판 폴더> <판 폴더>                        # 한 판으로 맞추고 다른 판으로 견준다 (양쪽 다)
"""

import itertools
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]

STEP_DEG = 360.0 / 4096.0
"""서보 한 칸 [°]"""
BAND = 1.5
"""컨트롤러가 더 밀지 않는 차이 [칸] (horibot `runloop.rs`의 `SAG_DEADBAND_STEPS`. 맞춘 값이 아니다)"""

SIDE_N_PER_M = 55.0
"""서보 센서 뒤에서 관절 5가 비틀려 밀대 끝이 옆으로 무른 정도 [N/m]. 셈한 값이다 (확인 필요): 카메라 보정에서 맞춘 J5 무름
18.7 °/N·m(버팀 토크 0.06 N·m 안)에 J5 축에서 밀대 끝까지 235 mm를 넣었다. 0.26 N이 넘으면 덜 물러 그 몫은 93 N/m다. 지금까지
쓴 204 N/m(1 N에 4.9 mm)는 같은 무름을 손가락 끝(J5 축에서 123 mm)에서 셈한 것이라 밀대 끝의 값이 아니다"""
PUSH_MM_PER_N = 1.7
"""서보 센서 뒤에서 팔이 미는 쪽으로 물러나는 양 [mm/N], ± 0.7 (확인 필요). 휨이 1 mm 늘 때 가만한 아래층이 팔 셈으로
0.50 ± 0.21 mm 멀어 보인 것(걸음 111개의 차)을, 재지 않은 도구 단단함 290 N/m로 나눴다"""


# 팔의 기구학 (horibot data/robot.toml의 [kinematics], data/calibration.toml의 축 기울기, installation.toml의 끝점)
ORIGINS = (
    np.array(
        [[0, 0, 0], [0, 0, 160], [0, 0, 220], [0, 0, 180], [0, 79.21, 0], [0, 0, 70.31]], float
    )
    * 1e-3
)
AXES = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], float)
TILTS_DEG = np.zeros((6, 3))
TILTS_DEG[0, :2] = (-1.0756533, 0.5793945)
TILTS_DEG[3, [0, 2]] = (-0.1089342, 0.2744067)
FLANGE = np.array([0.0, 32.6, 0.0]) * 1e-3
FLANGE_R = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
TIP_M = (90.4 + 114.5) * 1e-3
"""플랜지에서 밀대 끝까지: 그리퍼 끝점 90.4 mm, 거기서 밀대 끝까지 114.5 mm (`push_tower.py`의 `TIP_BELOW_TCP_MM`)"""


def turn(v: F) -> F:
    """회전 벡터 [rad] → 회전 행렬."""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


TILTS = [turn(np.radians(t)) for t in TILTS_DEG]


def tip_pose(q_deg: F) -> tuple[F, F]:
    """관절 각 [°] → 밀대 끝의 자리 [m]와 방향 (로봇 베이스 좌표계). 기록의 `tcp`와 0.001 mm까지 같다."""
    R, p = np.eye(3), np.zeros(3)
    for k in range(6):
        p = p + R @ ORIGINS[k]
        R = R @ TILTS[k] @ turn(AXES[k] * np.radians(q_deg[k]))
    p = p + R @ FLANGE
    R = R @ FLANGE_R
    return p + R[:, 2] * TIP_M, R


@dataclass(frozen=True)
class Pose:
    """미는 팔 자세: 끝면 앞 `at_mm`에 섰을 때의 관절 각과 미는 쪽."""

    q_deg: tuple[float, ...]
    push: tuple[float, float]
    """미는 쪽 (로봇 베이스 좌표계의 수평 단위 벡터)"""
    at_mm: float = -3.0
    shaky_mm: tuple[float, float] | None = None
    """12-23 기록에서 관절 3이 떤 구간 (시킨 자리 [mm])"""


@dataclass(frozen=True)
class Fit:
    """관절마다의 값."""

    keep: tuple[float, ...]
    """움직여 선 자리가 앞 걸음의 어긋남을 따르는 몫 (0: 새로 선다, 1: 그대로 지닌다)"""
    spread: tuple[float, ...]
    """그 둘레의 흩어짐 [칸]. ±1.5칸에서 자른다. 크면 고르게 선다"""
    stay: tuple[float, ...]
    """목표에서 1.5칸 안일 때 가만히 있는 몫"""
    shake: float
    """떠는 동안 관절 3이 오가는 반폭 [칸]"""


@dataclass
class Arm:
    """한 자세로 미는 팔."""

    pose: Pose
    fit: Fit = field(default_factory=lambda: FIT)
    known: dict[bytes, tuple[F, F]] = field(default_factory=dict, repr=False)

    def frame(self) -> F:
        """줄마다 미는 쪽, 옆, 위 (로봇 베이스 좌표계)."""
        d = np.array([*self.pose.push, 0.0])
        d /= np.linalg.norm(d)
        up = np.array([0.0, 0.0, 1.0])
        return np.stack([d, np.cross(up, d), up])

    def targets(self, base: F) -> tuple[F, F]:
        """시킨 자리 (걸음, 3) [m] → 관절 목표 (걸음, 6) [칸]와, 관절 한 칸에 끝이 가는 양 (걸음, 3, 6) [m]. 방향은 그대로 둔다."""
        key = base.tobytes()
        if key not in self.known:
            axes = self.frame()
            q = np.array(self.pose.q_deg, float)
            p0, R0 = tip_pose(q)
            face = axes @ p0 - np.array([self.pose.at_mm * 1e-3, 0.0, 0.0])
            counts, slopes = [], []
            for want in base + face:
                J = np.zeros((6, 6))
                for _ in range(3):
                    p, R = tip_pose(q)
                    for j in range(6):
                        pj, Rj = tip_pose(q + np.eye(6)[j] * STEP_DEG)
                        J[:3, j], J[3:, j] = axes @ (pj - p), twist(Rj @ R.T)
                    # 자리 [m]와 방향 [rad]을 비슷한 크기로 맞춰 푼다
                    miss = np.r_[want - axes @ p, twist(R0 @ R.T)]
                    q = q + np.linalg.solve(J, miss) * STEP_DEG
                counts.append(q / STEP_DEG)
                slopes.append(J[:3].copy())
            self.known[key] = np.array(counts), np.array(slopes)
        return self.known[key]

    def walk(self, base: F, rng: np.random.Generator, shaky: bool = True) -> F:
        """시킨 밑동 자리 줄 [m] → 걸음이 끝났을 때의 실제 밑동 자리 줄 (걸음, 3) [m]: 미는 쪽, 옆, 위.

        base는 미는 쪽만 (걸음,) 또는 (걸음, 3)이고, 0은 블록 끝면이다. 앞에서 곧게 다가와 첫 자리에 선 것으로 친다.
        shaky=False면 관절 3이 떨지 않는다: 12-23 밤에 컨트롤러가 떠는 자세의 게인을 낮추게 고쳤다 (실물 확인 필요)."""
        base = np.asarray(base, float)
        if base.ndim == 1:
            base = np.column_stack([base, np.zeros((len(base), 2))])
        target, slope = self.targets(base)
        away = np.sign(target[-1] - target[0])
        # 서보 칸의 경계가 목표에 견주어 어디인지는 밀 때마다 다르다. 다가오는 길이 길어 모든 관절이 움직여 선다
        at = target[0] - np.where(away == 0, 1.0, away) * (10.0 + rng.random(6))
        out = np.empty_like(base)
        last = target[0] - away
        off = rng.uniform(-BAND, BAND, 6)
        for i, goal in enumerate(target):
            for j in range(6):
                side = 1.0 if goal[j] >= last[j] else -1.0
                at[j] += side * self._moves(j, side * (at[j] - goal[j]), side * off[j], rng)
            off = at - goal
            seen = off.copy()
            if (
                shaky
                and self.pose.shaky_mm
                and self.pose.shaky_mm[0] <= base[i, 0] * 1e3 <= self.pose.shaky_mm[1]
            ):
                seen[2] = self.fit.shake * np.sin(rng.uniform(0, 2 * np.pi))
            out[i] = base[i] + slope[i] @ seen
            last = goal
        return out

    def _moves(self, j: int, behind: float, before: float, rng: np.random.Generator) -> int:
        """관절 j가 이번 걸음에 도는 칸. behind는 가만히 있을 때의 어긋남(목표에 못 미치면 음수), before는
        앞 걸음 끝의 어긋남이다."""
        if abs(behind) <= BAND and rng.random() < self.fit.stay[j]:
            return 0
        k = choices(behind)
        if not len(k):
            return 0
        w = weights(behind + k, self.fit.keep[j] * np.clip(before, -BAND, BAND), self.fit.spread[j])
        return int(rng.choice(k, p=w))


def twist(R: F) -> F:
    """작은 회전 행렬 → 회전 벡터 [rad]."""
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2


def choices(behind: float) -> NDArray[np.int64]:
    """1.5칸 안에 서는, 한 칸 넘게 도는 칸 수들. 이미 안이면 앞으로만 돈다 (기록에서 되돌아온 것은 드물다)."""
    k = np.arange(np.ceil(-BAND - behind), np.floor(BAND - behind) + 1).astype(np.int64)
    return k[k > 0] if abs(behind) <= BAND else k[k != 0]


def weights(ends: NDArray[Any], center: float, spread: float) -> F:
    """설 수 있는 자리(ends)마다의 몫."""
    w = np.exp(-0.5 * ((ends - center) / spread) ** 2) + 1e-12
    return w / w.sum()


@dataclass
class Push:
    """기록의 밀기 하나."""

    name: str
    pose: Pose
    sent: F
    at: F
    """`at_mm`"""
    off: F
    """걸음 끝의 어긋남 (걸음, 3) [mm]: 미는 쪽, 옆, 위"""
    q: F
    """걸음 끝의 관절 각 [칸]"""
    target: F
    shaking: NDArray[np.bool_]
    """관절 3이 떨던 걸음"""
    shake: float
    """떤 걸음에서 오간 반폭 [칸]의 가운데 값"""


def read_game(game: Path) -> list[Push]:
    """판 기록에서 밀기마다 걸음 끝(다음 명령 앞 0.25초)의 관절과 끝 자리를 뽑는다."""
    from mcap.reader import make_reader

    t, q, target = [], [], []
    moves: list[tuple[float, bool, F, list[float]]] = []
    with open(game / "bus/bus.mcap", "rb") as f:
        for _, ch, m in make_reader(f).iter_messages(
            topics=["robot/horibot/state", "robot/horibot/record"]
        ):
            d: dict[str, Any] = json.loads(m.data)
            if ch.topic.endswith("state"):
                c = d["body"].get("controller")
                if c and c.get("target_deg"):
                    t.append(d["t"] / 1e3)
                    q.append(c["q_deg"])
                    target.append(c["target_deg"])
                continue
            req, reply = d["body"].get("request"), d["body"].get("reply")
            if not isinstance(req, dict) or req.get("type") != "move" or reply["code"] != "ok":
                continue
            motion = req["body"]["motion"]
            way = reply["result"]["plan"]["waypoints_deg"][-1]
            tip, _ = tip_pose(np.array(way, float))
            moves.append((d["body"]["reply_t"] / 1e3, bool(motion.get("guard")), tip, way))
    times, Q, G = np.array(t), np.array(q) / STEP_DEG, np.array(target) / STEP_DEG
    rows = [
        json.loads(s) for s in (game / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    starts = np.array([m[0] for m in moves])
    guarded = [m for m in moves if m[1]]
    out: list[Push] = []
    first = [i for i, r in enumerate(rows) if r["k"] == 1] + [len(rows)]
    for a, b in itertools.pairwise(first):
        part, steps = rows[a:b], guarded[a:b]
        way = steps[-1][2] - steps[0][2]
        way /= np.linalg.norm(way)
        pose = Pose(tuple(steps[0][3]), (float(way[0]), float(way[1])), float(part[0]["sent_mm"]))
        axes = Arm(pose, NAIVE).frame()
        qs, gs, off, shaking, wide = [], [], [], [], []
        for m in steps:
            later = starts[starts > m[0] + 0.01]
            end = min(float(later[0]) if len(later) else np.inf, m[0] + 3.4)
            i, k = np.searchsorted(times, [end - 0.25, end])
            j = np.searchsorted(times, end - 0.5)
            qs.append(np.median(Q[i:k], 0))
            gs.append(np.median(G[i:k], 0))
            off.append(axes @ (tip_pose(Q[k - 1] * STEP_DEG)[0] - m[2]) * 1e3)
            wide.append(float(np.ptp(Q[j:k, 2])))
            shaking.append(wide[-1] > 3.0)
        s = np.array(shaking)
        sent = np.array([r["sent_mm"] for r in part], float)
        if s.any():
            pose = Pose(
                pose.q_deg, pose.push, pose.at_mm, (float(sent[s].min()), float(sent[s].max()))
            )
        at = np.array([r["at_mm"] for r in part], float)
        shake = float(np.median(np.array(wide)[s]) / 2) if s.any() else np.nan
        out.append(
            Push(
                str(part[0]["layer"]),
                pose,
                sent,
                at,
                np.array(off),
                np.array(qs),
                np.array(gs),
                s,
                shake,
            )
        )
    return out


def fit_joints(pushes: Sequence[Push]) -> tuple[Fit, int, int]:
    """관절마다 서는 자리와 가만히 있는 몫을 맞춘다. 맞춘 값, 쓴 관절 걸음 수, 1.5칸 밖에 서서 뺀 수를 낸다."""
    keep, spread, stay = [], [], []
    used = left = 0
    for j in range(6):
        landed: list[tuple[F, int, float]] = []
        inside = stood = 0
        for p in pushes:
            for i in range(1, len(p.sent)):
                if j == 2 and (p.shaking[i] or p.shaking[i - 1]):
                    continue
                side = 1.0 if p.target[i, j] >= p.target[i - 1, j] else -1.0
                before = side * (p.q[i - 1, j] - p.target[i - 1, j])
                behind = side * (p.q[i - 1, j] - p.target[i, j])
                went = int(np.rint(side * (p.q[i, j] - p.q[i - 1, j])))
                used += 1
                if abs(behind) <= BAND:
                    inside += 1
                    stood += went <= 0
                k = choices(behind)
                if went in k:
                    landed.append(
                        (
                            behind + k,
                            int(np.flatnonzero(k == went)[0]),
                            float(np.clip(before, -BAND, BAND)),
                        )
                    )
                elif went or abs(behind) > BAND:
                    left += 1
        best = (-np.inf, 0.0, 9.0)
        for r in (0.0, 0.25, 0.5, 0.75, 1.0):
            for s in (0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.3, 1.8, 3.0, 9.0):
                like = sum(float(np.log(weights(e, r * b, s)[n])) for e, n, b in landed)
                if like > best[0] + 1e-9:
                    best = (like, r, s)
        keep.append(best[1])
        spread.append(best[2])
        # 한 판에 몇 번 없는 관절이 0이나 1로 굳지 않게 하나씩 더해 센다
        stay.append(round((stood + 1) / (inside + 2), 2))
    shakes = [p.shake for p in pushes if np.isfinite(p.shake)]
    shake = round(float(np.median(shakes)), 1) if shakes else FIT.shake
    return Fit(tuple(keep), tuple(spread), tuple(stay), shake), used, left


NAIVE = Fit((0.0,) * 6, (9.0,) * 6, (1.0,) * 6, 3.5)
"""맞추지 않은 모형: 1.5칸 밖이면 움직여 안의 아무 칸에나 고르게 서고, 안이면 가만히 있다. 떠는 폭만 기록에서 왔다"""
FIT = Fit(
    keep=(0.75, 1.0, 1.0, 0.0, 0.75, 0.0),
    spread=(1.3, 0.85, 0.5, 1.3, 1.0, 0.4),
    stay=(0.38, 0.65, 0.10, 0.69, 0.47, 0.95),
    shake=3.6,
)
"""12-23 두 판(20-48-22, 21-13-38)의 밀기 여섯, 걸음 117개에서 맞췄다: 관절 걸음 643개, 1.5칸 밖에 서서 뺀 것 18개(거의
관절 1). 관절 5의 keep은 두 판이 엇갈린다 (0과 0.75, 확인 필요). 관절 6은 걸음마다 0.1칸도 안 돌아 근거가 적다"""

POSES: Mapping[str, Pose] = {
    "12": Pose(
        (-54.0888, 41.9186, 130.4352, 188.8668, 54.3179, -1.1736), (0.0, 1.0), shaky_mm=(11.0, 38.0)
    ),
    "11": Pose((-31.5445, -107.8242, 118.6728, 168.1733, 50.7942, 1.6461), (1.0, 0.0)),
    "9": Pose((-28.4849, -16.0554, -127.1611, 322.2777, 53.8547, 1.6084), (0.99825, 0.05906)),
    "8": Pose((-50.7745, 65.3439, 120.1137, 175.7610, 54.4548, -1.2836), (-0.05907, 0.99825)),
    "7": Pose((-33.7422, -28.9731, -124.7295, 332.8763, 52.5864, 1.5607), (0.99826, 0.05904)),
    "10": Pose(
        (-47.8149, 54.1858, 122.3732, 184.6697, 51.4788, -1.3095),
        (-0.05906, 0.99825),
        shaky_mm=(-3.0, 12.0),
    ),
}
"""12-23에 민 여섯 자세 (이름은 민 층). 로봇이 받은 계획의 첫 걸음 관절 각이다"""


def measures(sent: Sequence[F], at: Sequence[F], off: Sequence[F]) -> dict[str, float]:
    """밀기 여럿의 걸음 자리(at) [mm]와 어긋남(off) [mm]에서 견줄 숫자들."""
    one: list[float] = []
    pairs: dict[int, list[tuple[float, float]]] = {1: [], 2: [], 3: []}
    far: dict[int, list[float]] = {10: [], 20: [], 36: []}
    for s, a in zip(sent, at, strict=True):
        ds, da = np.diff(s), np.diff(a)
        one += list(da[np.abs(ds - 1.0) < 1e-6])
        for lag, box in pairs.items():
            box += list(zip((da - ds)[:-lag], (da - ds)[lag:], strict=True))
        gap = s[None, :] - s[:, None]
        for mm, got in far.items():
            i, k = np.nonzero(np.abs(gap - mm) < 0.6)
            got += list(a[k] - a[i] - (s[k] - s[i]))
    out = {f"1 mm 걸음 {p} %": float(np.percentile(one, p)) for p in (5, 25, 50, 75, 95)}
    out["1 mm 걸음 표준편차"] = float(np.std(one))
    for lag, box in pairs.items():
        x = np.array(box)
        out[f"걸음 오차 상관 {lag}걸음"] = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    for mm, got in far.items():
        if len(got) > 2:
            out[f"{mm} mm 뒤 쌓인 어긋남 rms"] = float(np.sqrt(np.mean(np.square(got))))
    every = np.concatenate(off)
    for k, name in enumerate(("미는 쪽", "옆", "위")):
        out[f"어긋남 {name} 평균"] = float(every[:, k].mean())
        out[f"어긋남 {name} 표준편차"] = float(every[:, k].std())
    return out


def compare(pushes: Sequence[Push], fits: Mapping[str, Fit], rounds: int = 400) -> None:
    """떼어 둔 판을 같은 명령으로 여러 번 흉내 내어, 실물 숫자가 모형의 5 ~ 95 % 안에 드는지 찍는다."""
    real = measures([p.sent for p in pushes], [p.at for p in pushes], [p.off for p in pushes])
    seen: dict[str, dict[str, list[float]]] = {}
    for name, fit in fits.items():
        rng = np.random.default_rng(0)
        arms = [Arm(p.pose, fit) for p in pushes]
        box: dict[str, list[float]] = {k: [] for k in real}
        for _ in range(rounds):
            off = []
            for arm, p in zip(arms, pushes, strict=True):
                line = np.column_stack([p.sent, np.zeros((len(p.sent), 2))]) * 1e-3
                off.append((arm.walk(line, rng) - line) * 1e3)
            at = [p.sent + o[:, 0] for p, o in zip(pushes, off, strict=True)]
            for k, v in measures([p.sent for p in pushes], at, off).items():
                box[k].append(v)
        seen[name] = box
    print(f"  {'':26s} {'실물':>6s}" + "".join(f" | {n} 가운데 (5 ~ 95 %)" for n in fits))
    hits = dict.fromkeys(fits, 0)
    for k, v in real.items():
        text = f"  {k:26s} {v:+6.2f}"
        for name in fits:
            lo, mid, hi = np.percentile(seen[name][k], [5, 50, 95])
            ok = lo <= v <= hi
            hits[name] += ok
            text += f" | {mid:+6.2f} ({lo:+.2f} ~ {hi:+.2f}){'  ' if ok else ' ✗'}"
        print(text)
    print("  5 ~ 95 % 안에 든 숫자: " + ", ".join(f"{n} {h}/{len(real)}" for n, h in hits.items()))


def main() -> None:
    games = [Path(a) for a in sys.argv[1:]]
    if len(games) != 2:
        raise SystemExit(__doc__)
    runs = [read_game(g) for g in games]
    for fit_on, held in ((0, 1), (1, 0)):
        fit, used, left = fit_joints(runs[fit_on])
        print(
            f"\n맞춘 판 {games[fit_on].name}: 관절 걸음 {used}개 (1.5칸 밖에 서서 뺀 것 {left})\n  {fit}"
        )
        print(
            f"떼어 둔 판 {games[held].name}: 밀기 {len(runs[held])}, 걸음 {sum(len(p.sent) for p in runs[held])}"
        )
        compare(runs[held], {"맞춘 모형": fit, "맞추지 않은 모형": NAIVE})
    fit, used, left = fit_joints([p for r in runs for p in r])
    print(f"\n두 판을 합쳐 맞춘 값 (관절 걸음 {used}개, 뺀 것 {left}):\n  {fit}")
    for r in runs:
        for p in r:
            print(f'  "{p.name}": {p.pose}')


if __name__ == "__main__":
    main()
