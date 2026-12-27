"""휘는 손끝 읽기 (갈래 007, 2026-12-15): D405 왼쪽 눈 영상에서 펜을 칠한 표식 홈 여섯을 찾아 휨 [mm]을 읽는다.

표식 (horibot parts/jenga_tools.py의 mark_set): 도구의 +x 끝과 -x 끝에 한 벌씩, 벌마다 틀의 낮은 줄과 높은 줄, 덩이
줄이다. 줄은 도구 x 방향이고, 끝을 밀면 덩이 줄이 머리 쪽(도구 +z)으로 움직인다. 쉬는 때 덩이 줄은 틀의 높은 줄과 한
줄 위에 있다.

- 첫 짐작은 셈한 화면 자리다 (marks_px.json: 손목 D405 보정 값의 hand-eye와 left 렌즈 값, 설계의 도구 자리). 보정
  값의 틀림, 쥔 자리, 덜 끼운 도구로 수십 화소 어긋나고, 손 안에 비스듬히 물리면 돌아간다 (2026-12-27 실물 판: 5 ~ 7도).
  여섯 줄은 한 도구에 있으므로 두 벌을 같이 옮기고 돌려 보며 여섯 자리가 다 "양옆보다 어두운 줄"인 놓임을 찾는다
  (맞추기, `Placing`). 그 뒤로는 앞 장에서 찾은 자리 둘레만 보고, 한 벌만 읽히면 다른 벌의 자리도 같은 만큼 옮긴다.
- 줄 자리: 줄과 직각인 쪽으로 어두움의 무게 중심을 줄 길이를 따라 아홉 곳에서 재어 가운데 값을 쓴다 (화소 아래까지).
- 휨: 덩이 줄이 틀의 높은 줄에서 직각 쪽으로 떨어진 양(화소)에서 영점(쉬는 때의 값)을 빼고, "도구 z 1 mm가 몇
  화소"로 나눈다. 그 값은 설계 셈에, 틀의 두 줄 사이(높이 차 RULER)를 잰 값과 셈한 값의 비를 곱한 것이다 (거리와 렌즈
  값의 틀림을 덜어 낸다). 두 벌을 따로 읽고, 둘의 차를 믿음의 잣대로 쓴다.
- 어두움은 세 색 가운데 가장 어두운 값으로 본다: 어떤 색 펜이든 흰 PLA에서 가장 크게 갈린다. 줄이 얼마나 어두운지는 양옆
  밝기에 견준 몫으로 본다: 노출을 바꿔도 같은 값이라, 어두운 장과 흰 데가 날아간 장에서 같은 하한을 쓴다.

    uv run python build/wt/007-tools/rnd/007-tools/flex_read.py <장.png> [--j6 0] [--out <그림.png>]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

MARKS = Path(__file__).with_name("marks_px.json")
F = NDArray[np.float64]
Img = NDArray[np.float32]

LEVELS = ("low", "high", "mover")
SEARCH_PX = 60.0
"""맞추기: 도구를 옮겨 보는 넓이 (± 화소). 쥔 자리 2 mm가 7화소쯤이고, 나머지는 렌즈 값과 카메라 받침의 틀림이다"""
SEARCH_DEG = 10.0
"""맞추기: 도구를 돌려 보는 넓이 (± 도). 손 안에 비스듬히 물린 양과 J6 0점의 틀림이다 (2026-12-27 실물: 5 ~ 7도)"""
NEAR_DEG = 4.0
"""찾은 놓임 둘레에서 다시 맞출 때 돌려 보는 넓이 (± 도)"""
TRACK_PX = {"low": 5.0, "high": 5.0, "mover": 14.0}
"""앞 장의 자리에서 직각 쪽으로 찾는 넓이 (± 화소). 덩이는 멈춤턱 3 mm × 3.4화소보다 넓게"""
MIN_DARK = 0.15
"""줄이 양옆보다 어두운 몫의 하한 (양옆 밝기에 견준 것). 아래면 그 줄은 흐리다. 2026-12-27 실물 판의 장에서 표식 줄은 노출
5,000 ~ 80,000 µs에서 모두 0.19를 넘었다"""
FULL_DARK = 0.5
"""성기게 훑을 때 한 줄이 보탤 수 있는 몫의 위 끝: 아주 어두운 딴 줄 하나가 여섯 줄을 이기지 못하게"""
TIE = 0.1
"""다듬을 때 가장 좋은 점수와 이만큼 안이면 같은 자리로 보고 그 가운데를 쓴다: 줄이 긴 쪽으로는 몇 화소 옮겨도 점수가 같다"""
FLOOR = 12.0
"""몫을 셈할 때 양옆 밝기의 하한 (회색 단계): 캄캄한 데의 잡음이 큰 몫으로 나오지 않게"""
KEEP = 2000
"""맞추기에서 틀의 네 줄로 추려 덩이 줄까지 대 볼 후보의 수"""
BENT_MM = (0.0, 1.0, 2.0, 3.0)
"""맞추기에서 덩이 줄에 대 보는 휨: 밀다가 자리를 잃으면 휜 채로 다시 찾는다 (멈춤턱 3 mm)"""
SAMPLES = 9
"""줄 길이를 따라 재는 곳의 수"""


@dataclass(frozen=True)
class MarkPrior:
    """설계 셈의 표식 하나 (화면 화소)."""

    face: str
    """벌: "+x" | "-x\""""
    level: str
    """"low"(틀의 낮은 줄) | "high"(틀의 높은 줄) | "mover"(덩이 줄)"""
    center: F
    """가운데 (가로, 세로)"""
    along: F
    """줄 방향 (단위)"""
    across: F
    """줄과 직각 (단위): 도구 +z로 옮길 때 움직이는 쪽이 +"""
    half: float
    """줄 반길이"""
    width: float
    """홈 폭 (직각 쪽)"""
    z1: F
    """도구 +z 1 mm 옮김의 화면 옮김"""


def nearest_j6(j6: float, path: Path = MARKS) -> float:
    """marks_px.json에 있는 J6 가운데 j6에 가장 가까운 것 [°]."""
    keys = [float(k) for k in json.loads(path.read_text(encoding="utf-8"))["j6"]]
    return min(keys, key=lambda k: abs((k - j6 + 180.0) % 360.0 - 180.0))


def load_priors(j6: float, path: Path = MARKS) -> list[MarkPrior]:
    """J6 = j6 둘레의 셈한 표식 (marks_px.json에 있는 각 가운데 가장 가까운 것)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    marks = doc["j6"][f"{nearest_j6(j6, path):g}"]
    frame_z: dict[str, list[float]] = {}
    for m in marks:
        if m["part"] == "frame":
            frame_z.setdefault(m["face"], []).append(float(m["at_mm"][2]))
    out = []
    for m in marks:
        a, b = np.asarray(m["ends"][0], float), np.asarray(m["ends"][1], float)
        along = (b - a) / float(np.linalg.norm(b - a))
        across = np.array([-along[1], along[0]])
        z1 = np.asarray(m["z_plus_1mm"], float)
        if float(z1 @ across) < 0.0:
            across = -across
        w0, w1 = np.asarray(m["width_ends"][0], float), np.asarray(m["width_ends"][1], float)
        if m["part"] == "mover":
            level = "mover"
        else:
            level = "low" if float(m["at_mm"][2]) == min(frame_z[m["face"]]) else "high"
        out.append(
            MarkPrior(
                face=m["face"],
                level=level,
                center=np.asarray(m["center"], float),
                along=along,
                across=across,
                half=float(np.linalg.norm(b - a)) / 2.0,
                width=abs(float((w1 - w0) @ across)),
                z1=z1,
            )
        )
    return out


def gray_of(image: NDArray[np.uint8]) -> Img:
    """세 색 가운데 가장 어두운 값 (회색 영상이면 그대로)."""
    if image.ndim == 2:
        return image.astype(np.float32)
    return image.min(axis=2).astype(np.float32)


def sample(img: Img, pts: F) -> F:
    """pts (..., 2: 가로, 세로)의 쌍선형 값. 영상 밖은 가장자리 값."""
    h, w = img.shape
    u = np.clip(pts[..., 0], 0.0, w - 1.001)
    v = np.clip(pts[..., 1], 0.0, h - 1.001)
    u0 = u.astype(np.intp)
    v0 = v.astype(np.intp)
    fu = u - u0
    fv = v - v0
    flat = img.ravel()
    at = v0 * w + u0
    top = flat[at] * (1.0 - fu) + flat[at + 1] * fu
    bot = flat[at + w] * (1.0 - fu) + flat[at + w + 1] * fu
    return np.asarray(top * (1.0 - fv) + bot * fv, dtype=np.float64)


def darkness(
    img: Img, centers: F, m: MarkPrior, along: F | None = None, across: F | None = None
) -> F:
    """centers (n, 2)에 줄 m을 두었을 때 줄이 양옆보다 어두운 몫 (n,): 줄 위 아홉 곳의 평균이, 양옆(홈 폭의 반 + 2.5화소
    바깥) 가운데 어두운 쪽의 평균보다 얼마나 어두운가 (1이면 캄캄하다). 한쪽만 어두운 모서리는 작게 나온다. 줄마다 방향이
    다르면 along과 across를 (n, 2)로 준다."""
    a = m.along if along is None else along[:, None, :]
    n = m.across if across is None else across[:, None, :]
    t = np.linspace(-0.7, 0.7, SAMPLES) * m.half
    line = centers[:, None, :] + t[None, :, None] * a
    off = (m.width / 2.0 + 2.5) * n
    mid = sample(img, line).mean(axis=1)
    side = np.minimum(sample(img, line + off).mean(axis=1), sample(img, line - off).mean(axis=1))
    return (side - mid) / np.maximum(side, FLOOR)


def darkness_grid(img: Img, center: F, m: MarkPrior, along: F, across: F, us: F, vs: F) -> F:
    """줄 m의 가운데를 center에서 (us의 하나, vs의 하나)만큼 옮긴 자리마다의 `darkness` (len(us), len(vs)). us와 vs는 간격이 정수 화소로
    고르다: 줄 위의 점 하나가 옮김마다 읽는 화소가 격자라, 그림을 잘라 한 번에 읽는다 (넓은 찾기 한 번이 2.7초에서 0.2초로)."""
    step_u = round(float(us[1] - us[0])) if len(us) > 1 else 1
    step_v = round(float(vs[1] - vs[0])) if len(vs) > 1 else 1
    t = np.linspace(-0.7, 0.7, SAMPLES) * m.half
    off = (m.width / 2.0 + 2.5) * across
    first = center + np.array([us[0], vs[0]]) + t[:, None] * along
    starts = np.stack([first, first + off, first - off])
    whole = np.floor(starts).astype(np.intp)
    part = (starts - whole).astype(np.float32)
    nu, nv = len(us) * step_u, len(vs) * step_v
    lo = whole.reshape(-1, 2).min(axis=0)
    hi = whole.reshape(-1, 2).max(axis=0) + np.array([nu + 1, nv + 1])
    h, w = img.shape
    # 그림 밖의 화소는 가장자리의 값이다
    rows = np.clip(np.arange(lo[1], hi[1]), 0, h - 1)
    here = img[rows][:, np.clip(np.arange(lo[0], hi[0]), 0, w - 1)]
    means = []
    for corner, (fu, fv) in zip(whole - lo, part.transpose(0, 2, 1), strict=True):
        total = np.zeros((len(vs), len(us)), dtype=np.float32)
        for (x, y), a, b in zip(corner, fu, fv, strict=True):
            for dy, dx, k in (
                (0, 0, (1 - a) * (1 - b)),
                (0, 1, a * (1 - b)),
                (1, 0, (1 - a) * b),
                (1, 1, a * b),
            ):
                total += k * here[y + dy : y + dy + nv : step_v, x + dx : x + dx + nu : step_u]
        means.append(total.T.astype(np.float64) / SAMPLES)
    side = np.minimum(means[1], means[2])
    return np.asarray((side - means[0]) / np.maximum(side, FLOOR))


@dataclass(frozen=True)
class Placing:
    """셈한 자리에서 도구가 그림 안에서 옮겨지고 돌아간 양. 여섯 줄이 한 도구에 있어 같이 움직인다."""

    u: float = 0.0
    v: float = 0.0
    turn_deg: float = 0.0
    """표식 여섯의 가운데를 축으로 돈 각 (그림에서 시계 쪽이 +)"""

    def of(self, priors: list[MarkPrior]) -> list[MarkPrior]:
        """셈한 줄들을 이만큼 옮기고 돌린 것."""
        c, s = np.cos(np.radians(self.turn_deg)), np.sin(np.radians(self.turn_deg))
        R = np.array([[c, -s], [s, c]])
        mid = np.mean([m.center for m in priors], axis=0)
        at = mid + np.array([self.u, self.v])
        return [
            replace(
                m,
                center=at + R @ (m.center - mid),
                along=R @ m.along,
                across=R @ m.across,
                z1=R @ m.z1,
            )
            for m in priors
        ]

    def then(self, more: Placing) -> Placing:
        """이만큼 놓인 것이 거기서 more만큼 더 옮겨지고 돌아간 놓임."""
        return Placing(self.u + more.u, self.v + more.v, self.turn_deg + more.turn_deg)


def _best(
    img: Img, priors: list[MarkPrior], us: F, vs: F, turns: F, full: float, tie: float
) -> Placing:
    """옮김과 돎의 후보 가운데 여섯 줄이 가장 고르게 어두운 놓임 (점수가 tie 안으로 같은 것들의 가운데). 점수는 줄마다의 몫
    (full까지만 친다)의 합에, 벌마다 가장 흐린 줄의 몫을 두 번 더 얹은 것이다: 세 줄이 다 맞은 벌을 두 줄만 맞은 벌보다 높게
    친다. 틀의 네 줄로 먼저 KEEP개를 추리고, 덩이 줄은 거기에만, 휜 때의 자리에도 대 본다."""
    U, V, T = (x.ravel() for x in np.meshgrid(us, vs, np.radians(turns), indexing="ij"))
    mid = np.mean([m.center for m in priors], axis=0)
    faces = sorted({m.face for m in priors})

    def dark(m: MarkPrior, k: NDArray[np.intp], bent: float = 0.0) -> F:
        c, s = np.cos(T[k]), np.sin(T[k])

        def turned(v: F) -> F:
            return np.stack([c * v[0] - s * v[1], s * v[0] + c * v[1]], axis=1)

        centers = mid + np.stack([U[k], V[k]], axis=1) + turned(m.center + bent * m.z1 - mid)
        return np.clip(darkness(img, centers, m, turned(m.along), turned(m.across)), -0.3, full)

    def points(lines: list[F]) -> F:
        return np.sum(lines, axis=0) + 2.0 * np.min(lines, axis=0)

    def everywhere(m: MarkPrior) -> F:
        """후보 모두에서 틀의 줄 m이 어두운 몫 (U, V, T의 차례대로)."""
        out = np.empty((len(us), len(vs), len(turns)))
        for k, rad in enumerate(np.radians(turns)):
            R = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
            at = mid + R @ (m.center - mid)
            out[:, :, k] = darkness_grid(img, at, m, R @ m.along, R @ m.across, us, vs)
        return np.clip(out.ravel(), -0.3, full)

    left = np.arange(len(U))
    frame = {
        f: [everywhere(m) for m in priors if m.face == f and m.level != "mover"] for f in faces
    }
    rough = np.sum([points(lines) for lines in frame.values()], axis=0)
    if len(left) > KEEP:
        left = np.argpartition(-rough, KEEP)[:KEEP]
    score = np.full(len(left), -np.inf)
    for bent in BENT_MM:
        total = np.zeros(len(left))
        for f in faces:
            mover = [dark(m, left, bent) for m in priors if m.face == f and m.level == "mover"]
            total += points([line[left] for line in frame[f]] + mover)
        score = np.maximum(score, total)
    top = left[score >= score.max() - tie]
    return Placing(float(U[top].mean()), float(V[top].mean()), float(np.degrees(T[top].mean())))


def place(
    img: Img, priors: list[MarkPrior], search: float = SEARCH_PX, turn: float = SEARCH_DEG
) -> Placing:
    """도구의 놓임을 찾는다: 3화소·1도씩 성기게 훑고, 가장 좋은 곳 둘레를 1화소·0.25도씩 다시 본다."""

    def span(reach: float, step: float, at: float = 0.0) -> F:
        n = round(reach / step)
        return at + step * np.arange(-n, n + 1, dtype=np.float64)

    rough = _best(
        img, priors, span(search, 3.0), span(search, 3.0), span(turn, 1.0), FULL_DARK, 0.0
    )
    return _best(
        img,
        priors,
        span(3.0, 1.0, rough.u),
        span(3.0, 1.0, rough.v),
        span(1.0, 0.25, rough.turn_deg),
        1.0,
        TIE,
    )


@dataclass(frozen=True)
class Found:
    center: F
    contrast: float
    """양옆보다 어두운 몫 (`darkness`)"""


def refine(img: Img, m: MarkPrior, guess: F, reach: float) -> Found:
    """guess 둘레에서 줄 m의 가운데: 직각 쪽 ±reach에서 가장 어두운 자리 → 줄 방향 ±4화소로 가운데 맞추기 → 줄 위
    아홉 곳의 직각 단면에서 어두움 무게 중심의 가운데 값 (화소 아래)."""
    offs = np.arange(-reach, reach + 0.25, 0.5)
    cands = guess + offs[:, None] * m.across
    c = darkness(img, cands, m)
    k = int(np.argmax(c))
    center = cands[k]
    offs_a = np.arange(-4.0, 4.25, 0.5)
    c2 = darkness(img, center + offs_a[:, None] * m.along, m)
    center = center + offs_a[int(np.argmax(c2))] * m.along
    t = np.linspace(-0.7, 0.7, SAMPLES) * m.half
    reach_w = m.width / 2.0 + 4.0
    o = np.arange(-reach_w, reach_w + 0.01, 0.25)
    pts = center + t[:, None, None] * m.along + o[None, :, None] * m.across
    prof = sample(img, pts)
    edge = np.concatenate([prof[:, :6], prof[:, -6:]], axis=1)
    bg = np.median(edge, axis=1, keepdims=True)
    dark = np.clip(bg - prof, 0.0, None) * (np.abs(o) <= m.width / 2.0 + 1.5)[None, :]
    wsum = dark.sum(axis=1)
    good = wsum > 0
    if good.any():
        pos = (dark * o[None, :]).sum(axis=1)[good] / wsum[good]
        center = center + float(np.median(pos)) * m.across
    return Found(center, float(np.max(c)))


@dataclass
class SetReading:
    """벌 하나의 읽기 (한 장)."""

    face: str
    centers: dict[str, list[float]]
    contrast: dict[str, float]
    """줄마다 양옆보다 어두운 몫"""
    offset_px: float
    """(덩이 줄 - 높은 줄) · 직각 [화소]"""
    ruler_px: float
    """(낮은 줄 - 높은 줄) · 직각 [화소]: 낮은 줄은 도구 -z 쪽이라 음수다"""
    ok: bool
    why: str = ""


@dataclass
class FrameReading:
    """장 하나의 읽기."""

    sets: dict[str, SetReading] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return any(s.ok for s in self.sets.values())

    @property
    def why(self) -> str:
        return "; ".join(f"{f} {s.why}" for f, s in self.sets.items() if not s.ok)


class Reader:
    """표식 찾기와 따라가기. 첫 장(이나 세 장 잇따라 놓친 뒤)은 맞추기로 찾고, 그 뒤로는 앞 장의 자리 둘레만 본다."""

    def __init__(
        self,
        priors: list[MarkPrior],
        search: float = SEARCH_PX,
        turn: float = SEARCH_DEG,
        start: Placing | None = None,
    ) -> None:
        self.start = start or Placing()
        """찾기 전부터 아는 놓임 (같은 도구를 앞서 본 것)"""
        self.priors = self.start.of(priors)
        """start만큼 옮긴 셈한 줄들: 그 둘레를 찾는다"""
        self.search = search
        """맞추기에서 도구를 옮겨 보는 넓이 (± 화소)"""
        self.turn = turn
        """맞추기에서 도구를 돌려 보는 넓이 (± 도)"""
        self.faces = sorted({m.face for m in priors})
        self.by = {(m.face, m.level): m for m in self.priors}
        """찾은 놓임으로 옮기고 돌린 줄들 (찾기 전에는 아는 자리)"""
        self.placing: Placing | None = None
        """셈한 자리에서 도구가 놓인 만큼 (start까지 더한 것): 한 벌이라도 읽혔을 때만 있다"""
        self.sure = False
        """두 벌이 함께 읽힌 적이 있다. 한 벌로만 잡은 놓임은 돈 각이 흐려, 다른 벌의 자리를 믿지 않는다"""
        self.at: dict[tuple[str, str], F] | None = None
        self.misses = 0

    def near(self, search: float, j6: float) -> Reader:
        """찾은 놓임을 J6 = j6의 셈한 자리에 얹은 새 읽개: 같은 도구를 쥔 채 다른 곳에서 볼 때 그 둘레만 다시 맞춘다. 두 벌이
        함께 읽힌 적이 없으면 처음부터 넓게 찾는다."""
        if self.placing is None or not self.sure:
            return Reader(load_priors(j6))
        return Reader(load_priors(j6), search, NEAR_DEG, self.placing)

    def across(self, face: str) -> F:
        """벌의 직각 방향 (세 줄의 평균)."""
        v = np.sum([self.by[(face, lv)].across for lv in LEVELS], axis=0)
        return v / float(np.linalg.norm(v))

    def read(self, image: NDArray[np.uint8]) -> FrameReading:
        img = gray_of(image)
        placed: Placing | None = None
        if self.at is None:
            placed = place(img, self.priors, self.search, self.turn)
            self.by = {(m.face, m.level): m for m in placed.of(self.priors)}
            self.at = {key: m.center for key, m in self.by.items()}
            self.sure = False
        out = FrameReading({face: self._set(img, face, self.at) for face in self.faces})
        seen = [face for face in self.faces if out.sets[face].ok]
        if len(seen) == 1 and not self.sure:
            self._swing(img, seen[0], out, self.at)
        self._follow(out, self.at)
        if out.ok:
            self.misses = 0
            self.placing = self.placing if placed is None else self.start.then(placed)
            self.sure = self.sure or all(s.ok for s in out.sets.values())
        else:
            self.misses += 1
            if self.misses >= 3 or self.placing is None:
                self.at = None
        return out

    def _set(self, img: Img, face: str, at: dict[tuple[str, str], F]) -> SetReading:
        """벌 하나를 at 둘레에서 읽는다."""
        n = self.across(face)
        found = {
            lv: refine(img, self.by[(face, lv)], at[(face, lv)], TRACK_PX[lv]) for lv in LEVELS
        }
        weak = [lv for lv in LEVELS if found[lv].contrast < MIN_DARK]
        c = {lv: found[lv].center for lv in LEVELS}
        ruler = float((c["low"] - c["high"]) @ n)
        ruler_pred = float((self.by[(face, "low")].center - self.by[(face, "high")].center) @ n)
        why = ""
        if weak:
            why = "흐림: " + ", ".join(f"{lv} {found[lv].contrast:.2f}" for lv in weak)
        elif not 0.6 <= ruler / ruler_pred <= 1.6:
            why = f"틀의 두 줄 사이가 {ruler:.1f}화소 (셈 {ruler_pred:.1f})"
        return SetReading(
            face=face,
            centers={lv: [float(c[lv][0]), float(c[lv][1])] for lv in LEVELS},
            contrast={lv: round(found[lv].contrast, 2) for lv in LEVELS},
            offset_px=float((c["mover"] - c["high"]) @ n),
            ruler_px=ruler,
            ok=not why,
            why=why,
        )

    def _swing(self, img: Img, seen: str, out: FrameReading, at: dict[tuple[str, str], F]) -> None:
        """한 벌(seen)만 읽혔으면 그 벌을 축으로 도구를 돌려 보며 다른 벌을 찾는다. 세 줄이 다 보이는 각이 있으면 그만큼 돌린다."""
        frame = ("low", "high")
        mid = np.mean([self.by[(seen, lv)].center for lv in frame], axis=0)
        here = np.mean([out.sets[seen].centers[lv] for lv in frame], axis=0)
        best: tuple[float, dict[tuple[str, str], MarkPrior]] | None = None
        for deg in np.arange(-SEARCH_DEG, SEARCH_DEG + 0.1, 0.25):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            R = np.array([[c, -s], [s, c]])
            by = {
                key: replace(
                    m,
                    center=here + R @ (m.center - mid),
                    along=R @ m.along,
                    across=R @ m.across,
                    z1=R @ m.z1,
                )
                for key, m in self.by.items()
            }
            others = [m for (face, _), m in by.items() if face != seen]
            worst = min(
                float(
                    darkness(
                        img,
                        np.stack(
                            [
                                m.center + b * m.z1
                                for b in (BENT_MM if m.level == "mover" else (0.0,))
                            ]
                        ),
                        m,
                    ).max()
                )
                for m in others
            )
            if worst >= MIN_DARK and (best is None or worst > best[0]):
                best = worst, by
        if best is None:
            return
        self.by = best[1]
        for (face, lv), m in self.by.items():
            if face != seen:
                at[(face, lv)] = m.center
        for face in self.faces:
            out.sets[face] = self._set(img, face, at)

    def _follow(self, out: FrameReading, at: dict[tuple[str, str], F]) -> None:
        """다음 장에서 볼 자리: 읽힌 벌은 찾은 자리, 안 읽힌 벌은 읽힌 벌의 틀이 옮겨 간 만큼 같이 옮긴 자리."""
        seen = {f: s for f, s in out.sets.items() if s.ok}
        steps = [
            np.asarray(s.centers[lv]) - at[(f, lv)]
            for f, s in seen.items()
            for lv in ("low", "high")
        ]
        for face in self.faces:
            for lv in LEVELS:
                if face in seen:
                    at[(face, lv)] = np.asarray(seen[face].centers[lv])
                elif steps:
                    at[(face, lv)] = at[(face, lv)] + np.mean(steps, axis=0)


@dataclass(frozen=True)
class Zero:
    """영점과 화소 → mm (벌마다)."""

    offset_px: dict[str, float]
    """쉬는 때의 (덩이 - 높은 줄) [화소]"""
    px_per_mm: dict[str, float]
    """도구 z 1 mm의 직각 옮김 [화소]: 설계 셈 × (잰 자 / 셈한 자)"""
    ruler_ratio: dict[str, float]
    """잰 자 / 셈한 자: 1에서 멀면 거리나 렌즈 값의 짐작이 틀렸다"""


def zero_of(reader: Reader, readings: list[FrameReading]) -> Zero:
    """쉬는 때의 장들로 영점을 잡는다 (벌마다 읽힌 장의 가운데 값)."""
    off: dict[str, float] = {}
    ppm: dict[str, float] = {}
    ratio: dict[str, float] = {}
    for face in reader.faces:
        good = [r.sets[face] for r in readings if face in r.sets and r.sets[face].ok]
        if not good:
            continue
        n = reader.across(face)
        low, high, mover = (reader.by[(face, lv)] for lv in LEVELS)
        ruler_pred = float((low.center - high.center) @ n)
        ratio[face] = float(np.median([s.ruler_px for s in good])) / ruler_pred
        ppm[face] = float(mover.z1 @ n) * ratio[face]
        off[face] = float(np.median([s.offset_px for s in good]))
    return Zero(off, ppm, ratio)


def deflection(r: FrameReading, zero: Zero) -> dict[str, float]:
    """벌마다의 휨 [mm] (덩이가 머리 쪽, 곧 끝을 밀 때 +). 읽힌 벌만."""
    return {
        face: (s.offset_px - zero.offset_px[face]) / zero.px_per_mm[face]
        for face, s in r.sets.items()
        if s.ok and face in zero.offset_px
    }


def mean_mm(d: dict[str, float]) -> float | None:
    return float(np.mean(list(d.values()))) if d else None


def draw(
    image: NDArray[np.uint8], reader: Reader, r: FrameReading, text: str = ""
) -> NDArray[np.uint8]:
    """찾은 줄을 그린 표식 둘레 (두 배로 키움)."""
    out = np.asarray(
        image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8
    )
    pts = []
    for face, s in r.sets.items():
        color = (0, 200, 0) if s.ok else (0, 0, 255)
        for lv in LEVELS:
            m = reader.by[(face, lv)]
            c = np.asarray(s.centers[lv])
            a, b = c - m.half * m.along, c + m.half * m.along
            off = (m.width / 2.0 + 3.0) * m.across
            for p, q in ((a + off, b + off), (a - off, b - off)):
                cv2.line(out, (round(p[0]), round(p[1])), (round(q[0]), round(q[1])), color, 1)
            pts.append(c)
    if not pts:
        return out
    arr = np.asarray(pts)
    u0, v0 = np.maximum(arr.min(axis=0) - 50, 0).astype(int)
    u1, v1 = np.minimum(arr.max(axis=0) + 50, [out.shape[1] - 1, out.shape[0] - 1]).astype(int)
    crop = cv2.resize(out[v0:v1, u0:u1], None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
    if text:
        cv2.putText(crop, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return np.asarray(crop, dtype=np.uint8)


def synth(
    priors: list[MarkPrior],
    *,
    deflection_mm: float = 0.0,
    shift: tuple[float, float] = (0.0, 0.0),
    noise: float = 2.0,
    seed: int = 0,
    ink: float = 70.0,
    face: float = 215.0,
    bg: float = 110.0,
    inked: bool = True,
    hide: tuple[str, ...] = (),
) -> NDArray[np.uint8]:
    """시험용 가짜 장: 어두운 바탕에 흰 턱 면, 그 위에 펜 줄 (덩이는 휨만큼 옮김). 흐림과 잡음을 더한다. hide의 벌은 그리지
    않는다 (딴 것이 가린 때)."""
    rng = np.random.default_rng(seed)
    h, w = 720, 1280
    img = np.tile(bg + 25.0 * np.arange(w, dtype=np.float64) / w, (h, 1))
    sx, sy = shift
    for m in priors:
        if m.face in hide:
            continue
        c = m.center + np.array([sx, sy]) + (deflection_mm * m.z1 if m.level == "mover" else 0.0)
        r = int(max(m.half + 4.0, m.width * 3.2) * 1.5) + 3
        u0, v0 = max(int(c[0]) - r, 0), max(int(c[1]) - r, 0)
        u1, v1 = min(int(c[0]) + r, w), min(int(c[1]) + r, h)
        yy, xx = np.mgrid[v0:v1, u0:u1].astype(np.float64)
        a = (xx - c[0]) * m.along[0] + (yy - c[1]) * m.along[1]
        b = (xx - c[0]) * m.across[0] + (yy - c[1]) * m.across[1]
        ledge = np.clip(0.5 + (m.half + 4.0 - np.abs(a)), 0, 1) * np.clip(
            0.5 + (m.width * 3.2 - np.abs(b)), 0, 1
        )
        win = img[v0:v1, u0:u1]
        win = win * (1 - ledge) + face * ledge
        if inked:
            cover = np.clip(0.5 + (m.half - np.abs(a)), 0, 1) * np.clip(
                0.5 + (m.width / 2.0 - np.abs(b)), 0, 1
            )
            win = win * (1 - cover) + ink * cover
        img[v0:v1, u0:u1] = win
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    img = img + rng.normal(0.0, noise, img.shape)
    g = np.clip(img, 0, 255).astype(np.uint8)
    return np.asarray(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="장 하나에서 표식을 찾아 화소 값을 찍는다 (영점이 없어 mm는 내지 않는다)"
    )
    ap.add_argument("image", type=Path)
    ap.add_argument("--j6", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"읽지 못했다: {args.image}")
    reader = Reader(load_priors(args.j6))
    r = reader.read(np.asarray(image, dtype=np.uint8))
    print("맞추기:", reader.placing)
    for face, s in r.sets.items():
        print(
            face,
            "읽힘" if s.ok else s.why,
            f"덩이-높은 {s.offset_px:.2f}, 자 {s.ruler_px:.2f}",
            s.contrast,
        )
    if args.out is not None:
        cv2.imwrite(str(args.out), draw(np.asarray(image, dtype=np.uint8), reader, r))


if __name__ == "__main__":
    main()
