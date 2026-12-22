"""휘는 손끝 읽기 (갈래 007, 2026-12-15): D405 왼쪽 눈 영상에서 펜을 칠한 표식 홈 여섯을 찾아 휨 [mm]을 읽는다.

표식 (horibot parts/jenga_tools.py의 mark_set): 도구의 +x 끝과 -x 끝에 한 벌씩, 벌마다 틀의 낮은 줄과 높은 줄, 덩이
줄이다. 줄은 도구 x 방향이고, 끝을 밀면 덩이 줄이 머리 쪽(도구 +z)으로 움직인다. 쉬는 때 덩이 줄은 틀의 높은 줄과 한
줄 위에 있다.

- 첫 짐작은 셈한 화면 자리다 (marks_px.json: 손목 D405 보정 값의 hand-eye와 left 렌즈 값, 설계의 도구 자리). 보정
  값의 틀림, 쥔 자리, 덜 끼운 도구로 수십 화소 어긋날 수 있어, 벌마다 세 줄을 같이 옮겨 보며 세 자리가 다 "양옆보다
  어두운 줄"인 옮김을 찾는다 (맞추기). 그 뒤로는 앞 장에서 찾은 자리 둘레만 본다.
- 줄 자리: 줄과 직각인 쪽으로 어두움의 무게 중심을 줄 길이를 따라 아홉 곳에서 재어 가운데 값을 쓴다 (화소 아래까지).
- 휨: 덩이 줄이 틀의 높은 줄에서 직각 쪽으로 떨어진 양(화소)에서 영점(쉬는 때의 값)을 빼고, "도구 z 1 mm가 몇
  화소"로 나눈다. 그 값은 설계 셈에, 틀의 두 줄 사이(높이 차 RULER)를 잰 값과 셈한 값의 비를 곱한 것이다 (거리와 렌즈
  값의 틀림을 덜어 낸다). 두 벌을 따로 읽고, 둘의 차를 믿음의 잣대로 쓴다.
- 어두움은 세 색 가운데 가장 어두운 값으로 본다: 어떤 색 펜이든 흰 PLA에서 가장 크게 갈린다.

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
"""맞추기: 벌을 옮겨 보는 넓이 (± 화소). 쥔 자리 2 mm가 7화소쯤이고, 나머지는 렌즈 값과 카메라 받침의 틀림이다"""
TRACK_PX = {"low": 5.0, "high": 5.0, "mover": 14.0}
"""앞 장의 자리에서 직각 쪽으로 찾는 넓이 (± 화소). 덩이는 멈춤턱 3 mm × 3.4화소보다 넓게"""
MIN_CONTRAST = 12.0
"""줄이 양옆보다 어두운 양의 하한 (회색 단계). 아래면 그 줄은 흐리다"""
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
    u0 = np.floor(u).astype(np.intp)
    v0 = np.floor(v).astype(np.intp)
    fu = u - u0
    fv = v - v0
    top = img[v0, u0] * (1.0 - fu) + img[v0, u0 + 1] * fu
    bot = img[v0 + 1, u0] * (1.0 - fu) + img[v0 + 1, u0 + 1] * fu
    return np.asarray(top * (1.0 - fv) + bot * fv, dtype=np.float64)


def contrast(img: Img, centers: F, m: MarkPrior) -> F:
    """centers (n, 2)에 줄 m을 두었을 때 줄이 양옆보다 어두운 양 (n,): 줄 위 아홉 곳의 평균과, 양옆(홈 폭의 반 + 2.5화소
    바깥) 가운데 어두운 쪽의 평균의 차. 한쪽만 어두운 모서리는 작게 나온다."""
    t = np.linspace(-0.7, 0.7, SAMPLES) * m.half
    line = centers[:, None, :] + t[None, :, None] * m.along
    off = (m.width / 2.0 + 2.5) * m.across
    mid = sample(img, line).mean(axis=1)
    side = np.minimum(sample(img, line + off).mean(axis=1), sample(img, line - off).mean(axis=1))
    return side - mid


def register(img: Img, marks: list[MarkPrior], search: float = SEARCH_PX) -> tuple[F, float]:
    """벌 하나(줄 셋)를 같이 옮겨 보아 셋의 어두움 합이 가장 큰 옮김 (가로, 세로)과, 그때 셋 가운데 가장 작은 어두움.
    하나라도 MIN_CONTRAST 아래면 그만큼 깎아, 줄 둘만 맞는 자리를 덜 고른다."""
    r = np.arange(-search, search + 0.5, 1.0)
    du, dv = np.meshgrid(r, r)
    shifts = np.stack([du.ravel(), dv.ravel()], axis=1)
    total = np.zeros(len(shifts))
    worst = np.full(len(shifts), np.inf)
    for m in marks:
        c = contrast(img, m.center + shifts, m)
        total += c
        worst = np.minimum(worst, c)
    score = total - 2.0 * np.maximum(0.0, MIN_CONTRAST - worst)
    best = int(np.argmax(score))
    return shifts[best], float(worst[best])


@dataclass(frozen=True)
class Found:
    center: F
    contrast: float


def refine(img: Img, m: MarkPrior, guess: F, reach: float) -> Found:
    """guess 둘레에서 줄 m의 가운데: 직각 쪽 ±reach에서 가장 어두운 자리 → 줄 방향 ±4화소로 가운데 맞추기 → 줄 위
    아홉 곳의 직각 단면에서 어두움 무게 중심의 가운데 값 (화소 아래)."""
    offs = np.arange(-reach, reach + 0.25, 0.5)
    cands = guess + offs[:, None] * m.across
    c = contrast(img, cands, m)
    k = int(np.argmax(c))
    center = cands[k]
    offs_a = np.arange(-4.0, 4.25, 0.5)
    c2 = contrast(img, center + offs_a[:, None] * m.along, m)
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
        moved: dict[str, F] | None = None,
    ) -> None:
        self.priors = priors
        self.search = search
        """맞추기에서 벌을 옮겨 보는 넓이 (± 화소). 탑 앞에서는 탑의 줄무늬에 맞지 않게 좁힌다 (`near`)"""
        self.moved = moved or {}
        """priors에 이미 더한 옮김 (벌마다, 화소)"""
        self.faces = sorted({m.face for m in priors})
        self.by = {(m.face, m.level): m for m in priors}
        self.at: dict[tuple[str, str], F] | None = None
        self.misses = 0
        self.registered: dict[str, list[float]] = {}
        """맞추기에서 찾은 옮김 (벌마다, 화소): 설계 셈이 얼마나 틀렸나"""

    def near(self, search: float, j6: float) -> Reader:
        """찾은 옮김을 J6 = j6의 셈한 자리에 더해 둔 새 읽개: 같은 도구를 쥔 채 다른 곳에서 볼 때, 그 둘레 search화소만
        다시 맞춘다."""
        zero = np.zeros(2)
        total = {
            f: self.moved.get(f, zero) + np.asarray(self.registered.get(f, zero), float)
            for f in self.faces
        }
        moved = [replace(m, center=m.center + total.get(m.face, zero)) for m in load_priors(j6)]
        return Reader(moved, search, total)

    def across(self, face: str) -> F:
        """벌의 직각 방향 (세 줄의 평균)."""
        v = np.sum([self.by[(face, lv)].across for lv in LEVELS], axis=0)
        return v / float(np.linalg.norm(v))

    def read(self, image: NDArray[np.uint8]) -> FrameReading:
        img = gray_of(image)
        if self.at is None:
            self.at = {}
            for face in self.faces:
                marks = [self.by[(face, lv)] for lv in LEVELS]
                shift, _worst = register(img, marks, self.search)
                self.registered[face] = [float(shift[0]), float(shift[1])]
                for m in marks:
                    self.at[(face, m.level)] = m.center + shift
        out = FrameReading()
        for face in self.faces:
            n = self.across(face)
            found = {
                lv: refine(img, self.by[(face, lv)], self.at[(face, lv)], TRACK_PX[lv])
                for lv in LEVELS
            }
            weak = [lv for lv in LEVELS if found[lv].contrast < MIN_CONTRAST]
            c = {lv: found[lv].center for lv in LEVELS}
            ruler = float((c["low"] - c["high"]) @ n)
            ruler_pred = float((self.by[(face, "low")].center - self.by[(face, "high")].center) @ n)
            why = ""
            if weak:
                why = "흐림: " + ", ".join(f"{lv} {found[lv].contrast:.0f}" for lv in weak)
            elif not 0.6 <= ruler / ruler_pred <= 1.6:
                why = f"틀의 두 줄 사이가 {ruler:.1f}화소 (셈 {ruler_pred:.1f})"
            out.sets[face] = SetReading(
                face=face,
                centers={lv: [float(c[lv][0]), float(c[lv][1])] for lv in LEVELS},
                contrast={lv: round(found[lv].contrast, 1) for lv in LEVELS},
                offset_px=float((c["mover"] - c["high"]) @ n),
                ruler_px=ruler,
                ok=not why,
                why=why,
            )
            if not why:
                for lv in LEVELS:
                    self.at[(face, lv)] = c[lv]
        if out.ok:
            self.misses = 0
        else:
            self.misses += 1
            if self.misses >= 3:
                self.at = None
        return out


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
) -> NDArray[np.uint8]:
    """시험용 가짜 장: 어두운 바탕에 흰 턱 면, 그 위에 펜 줄 (덩이는 휨만큼 옮김). 흐림과 잡음을 더한다."""
    rng = np.random.default_rng(seed)
    h, w = 720, 1280
    img = np.tile(bg + 25.0 * np.arange(w, dtype=np.float64) / w, (h, 1))
    sx, sy = shift
    for m in priors:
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
    print("맞추기 옮김:", reader.registered)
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
