"""도구를 든 손목 카메라의 장 (갈래 007, 2026-12-22): 실물(카메라 모듈과 캘리브레이션)이나 가짜(시뮬레이션 리허설).

가짜 장은 가짜 세상의 블록과 도구를 실제 렌즈·손-눈 값의 카메라 자리에서 그린 깊이와, 휨만큼 덩이 줄을 옮겨 그린 표식
영상이다. 읽는 코드(`flex_read`, `tower_feel`)는 실물과 같은 것을 쓴다.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import cv2
import flex_read as fr  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import numpy as np
from arm_error import Wrong  # pyright: ignore[reportMissingImports]
from numpy.typing import NDArray

F = NDArray[np.float64]
GAIN = 16.0
MARKS_HELD = fr.Placing(3.0, -5.5, 6.5)
"""가짜 장에서 도구가 손 안에 놓인 만큼: 12-27 실물 판의 밀기 15번에서 잰 것이다 (옮김 3화소와 5 ~ 6화소, 돎 6.0 ~ 7.1도)"""
ASK_TIMES, ASK_WAIT_S = 3, 1.0
"""카메라가 노출 바꾸기에 답하지 않으면 이만큼 쉬고 다시 묻는다. 12-27 실물 판에서 두 번 났고(USB 물음의 시간 초과) 그 뒤 물음은 다 되었다"""
STOP_MM = 3.0
"""도구의 멈춤턱"""
SLIP_MM = 0.2
"""잘 미끄러지는 블록을 밀 때의 휨: 12-23 실물 9·10·11·12층의 가운데 값이 0.04 ~ 0.16이었다"""
TIGHT_MM, TIGHT_SHARE = 1.1, 1 / 3
"""위층을 받치고 있는 블록의 휨과, 그런 블록의 몫: 12-23 실물에서 민 여섯 가운데 둘(7·8층)이 0.8 ~ 1.5였고 위층을 끌고 갔다"""


@dataclass(frozen=True)
class Shots:
    """잇달아 받은 장과 마지막 장을 찍은 때의 카메라 자리."""

    images: tuple[NDArray[np.uint8], ...]
    depths: tuple[NDArray[np.float32], ...]
    """깊이 [m] (0은 없음)"""
    K: F
    T_cam: F
    """카메라 → 셀 (4×4, m), 팔 셈"""
    t_ms: int


class Sight(Protocol):
    def shots(self, count: int, tag: str) -> Shots: ...

    def exposure(self, us: float, gain: float = GAIN) -> None: ...


class RealSight:
    """실물: horibot 카메라 모듈에 장을 묻고(모듈이 물은 장을 판 폴더에 남긴다), 찍은 때의 카메라 자리를 캘리브레이션
    도우미로 셈한다."""

    def __init__(self, camera: object, calibration: object) -> None:
        self.camera = camera
        self.calibration = calibration

    def shots(self, count: int, tag: str) -> Shots:
        from horibot_bus.calibration import Calibration
        from horibot_bus.camera import Camera

        from jenga_perception.hold import depth_of, image_of, lens_matrix

        assert isinstance(self.camera, Camera) and isinstance(self.calibration, Calibration)
        frames = self.camera.frames(count, streams=["depth", "left"], tag=tag)
        good = [f for f in frames if "left" in f.planes and "depth" in f.planes]
        if not good:
            raise RuntimeError(f"장이 오지 않았다: {tag}")
        last = good[-1]
        arm = self.calibration.pose_at(self.camera.camera, last.captured_ms)
        return Shots(
            images=tuple(image_of(f.planes["left"]) for f in good),
            depths=tuple(depth_of(f.planes["depth"]) for f in good),
            K=lens_matrix(arm.values, last.planes["depth"].head.mode),
            T_cam=np.asarray(arm.camera, float),
            t_ms=round(last.captured_ms),
        )

    def exposure(self, us: float, gain: float = GAIN) -> None:
        from horibot_bus import bus
        from horibot_bus.camera import Camera, CameraError

        assert isinstance(self.camera, Camera)
        for k in range(ASK_TIMES):
            try:
                self.camera.control(exposure=bus.ExposureFixed(exposure_us=us, gain=gain))
                return
            except CameraError:
                if k + 1 == ASK_TIMES:
                    raise
                time.sleep(ASK_WAIT_S)


# ---- 가짜 ----

Cuboid = tuple[F, F]
"""(자세 4×4 [m], 반 크기 3 [m])"""


def render_depth(
    boxes: Sequence[Cuboid],
    K: F,
    T_cam: F,
    shape: tuple[int, int] = (720, 1280),
    label: NDArray[np.int32] | None = None,
) -> NDArray[np.float32]:
    """상자들의 깊이 [m] (없으면 0): 카메라를 보는 면마다 화소의 평면 깊이를 셈해 가까운 것을 남긴다. label을 주면 보이는 면을 적는다:
    3 × 상자 번호 + 면이 보는 축 (0 길이, 1 폭, 2 두께)."""
    h, w = shape
    z = np.full(shape, np.inf)
    T_inv = np.linalg.inv(T_cam)
    for i, (T, half) in enumerate(boxes):
        C = T_inv @ T
        for axis in range(3):
            for s in (1.0, -1.0):
                n = C[:3, axis] * s
                c = C[:3, 3] + n * half[axis]
                if float(n @ c) >= 0.0:
                    continue
                a, b = ((axis + 1) % 3, (axis + 2) % 3)
                ea, eb = C[:3, a] * half[a], C[:3, b] * half[b]
                corners = np.array([c + ea + eb, c + ea - eb, c - ea - eb, c - ea + eb])
                if corners[:, 2].min() <= 0.02:
                    continue
                uv = corners @ K.T
                uv = uv[:, :2] / uv[:, 2:]
                u0, v0 = np.maximum(np.floor(uv.min(axis=0)), 0).astype(int)
                u1 = min(int(np.ceil(uv[:, 0].max())) + 1, w)
                v1 = min(int(np.ceil(uv[:, 1].max())) + 1, h)
                if u0 >= u1 or v0 >= v1:
                    continue
                mask = np.zeros((v1 - v0, u1 - u0), np.uint8)
                cv2.fillConvexPoly(mask, np.rint(uv - [u0, v0]).astype(np.int32), 1)
                yy, xx = np.nonzero(mask)
                rays = np.stack(
                    [
                        (xx + u0 - K[0, 2]) / K[0, 0],
                        (yy + v0 - K[1, 2]) / K[1, 1],
                        np.ones(len(xx)),
                    ],
                    axis=1,
                )
                depth = float(n @ c) / (rays @ n)
                window = z[v0:v1, u0:u1]
                nearer = depth < window[yy, xx]
                yy, xx = yy[nearer], xx[nearer]
                window[yy, xx] = depth[nearer]
                if label is not None:
                    label[v0:v1, u0:u1][yy, xx] = 3 * i + axis
    return np.where(np.isfinite(z), z, 0.0).astype(np.float32)


SHORT_M = 0.092
"""실물 카메라(D405, 1280 × 720)가 깊이로 낸 가장 가까운 값: 12-05·12-13 실물 장 376장에 이보다 작은 값이 하나도 없다"""


@lru_cache
def _field(size_px: float) -> NDArray[np.float32]:
    """size_px쯤의 얼룩으로 된 표준 정규 값의 큰 판. 0이면 화소마다 따로다. 장마다 새로 만들면 느려, 아무 데나 잘라 쓴다."""
    rng = np.random.default_rng(int(size_px))
    h, w = 1800, 2800
    if size_px == 0.0:
        return rng.standard_normal((h, w)).astype(np.float32)
    small = rng.standard_normal((h // 4, w // 4)).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), size_px / 8.0)
    small = np.asarray(small / float(small.std()), np.float32)
    return np.asarray(cv2.resize(small, (w, h)), np.float32)


def _blobs(rng: np.random.Generator, shape: tuple[int, int], size_px: float) -> NDArray[np.float32]:
    """얼룩 판에서 아무 데나 자른 한 장."""
    field = _field(size_px)
    y, x = (int(rng.integers(0, n - m)) for n, m in zip(field.shape, shape, strict=True))
    return field[y : y + shape[0], x : x + shape[1]]


def like_real(
    clean: NDArray[np.float32],
    label: NDArray[np.int32],
    rng: np.random.Generator,
    count: int,
    tower: int = 0,
) -> list[NDArray[np.float32]]:
    """그린 깊이(clean)를 실물 카메라가 낸 것처럼 망친 장 count장. label은 `render_depth`의 면 (탑이 아니면 음수).

    깨끗한 깊이로만 해 본 리허설은 실물에서 안 되는 것을 된다고 했다 (2026-12-23). 실물 장(12-05의 207장, 12-13의 169장)에서 잰 대로:
    - 92 mm보다 가까운 것은 못 읽고, 군데군데 92 ~ 95 mm라는 틀린 값을 낸다.
    - 블록의 긴 옆면은 무늬가 없어 절반만 읽히고, 면마다 -2 ~ +4.5 mm 통째로 벗어난 데다 얼룩마다 2 mm쯤 흔들린다. 200 mm보다 멀면 나아진다.
      통째로 벗어난 양은 카메라가 조금 옮겨 서도 거의 그대로다 (자리마다 0.5 mm쯤 흔들린다). tower가 같으면 그 양도 같다.
    - 홈 있는 끝면은 5 ~ 25 %가 비고 1 mm 안으로 맞는다. 구멍도 가늘다 (가로 9 px, 옆면은 44 px).
    - 앞의 물체는 가장자리가 0 ~ 1 mm 넓게 읽힌다.
    - 구멍과 얼룩의 절반은 같은 자리에서 찍은 장마다 그대로다: 여러 장의 가운데 값으로도 안 없어진다.
    - 아무것도 없는 곳에도 95 ~ 200 mm라는 헛점 얼룩이 드문드문 있다."""
    shape = clean.shape
    far = np.where(clean > 0.0, clean, np.float32(9.0))
    seen = clean[clean > 0.0]
    reach = 0 if len(seen) == 0 else round(rng.uniform(0.0, 0.64) / float(np.median(seen)))
    if reach:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        low = np.asarray(cv2.erode(far, kernel), np.float32)
        far = np.where(far - low > 0.01, low, far)
    there = far < 9.0
    # 면마다: 통째로 벗어난 양, 얼룩의 크기, 빈 몫의 문턱 (표준 정규 얼룩이 이보다 작으면 빈다, 로지스틱 어림). 맨 뒤는 탑이 아닌 것이다
    n = int(label.max()) + 1
    plain, top = np.arange(n) % 3 == 1, np.arange(n) % 3 == 2
    own = np.random.default_rng(tower)
    many = max(n, 900)  # 보이는 블록 수가 달라져도 같은 면은 같은 값이게
    same = np.where(plain, own.uniform(-2.0, 4.5, many)[:n], own.normal(-0.3, 0.5, many)[:n])
    shift = (same + rng.normal(0.0, 1.0, n) * np.where(plain, 0.5, 0.1)) * 1e-3
    wave = np.select([plain, top], [2.0, 1.0], 0.6) * 1e-3
    empty = np.where(plain, rng.uniform(0.35, 0.6, n), rng.uniform(0.05, 0.25, n))
    hole = np.log(empty / (1.0 - empty)) / 1.7
    lut = np.array([[*shift, 0.0], [*wave, 5e-4], [*hole, -1.3]], np.float32)
    shift_px, wave_px, hole_px = (np.take(row, label, mode="wrap") for row in lut)
    # 200 mm부터 구멍이 줄어 270 mm에서는 거의 없다
    hole_px = hole_px - np.clip((far - 0.2) / 0.07, 0.0, 1.0) * np.float32(1.5)
    fine = label % 3 == 0

    def holes(rng: np.random.Generator) -> NDArray[np.float32]:
        return np.where(fine, _blobs(rng, shape, 7.0), _blobs(rng, shape, 20.0))

    keep, bend, odd = holes(own), _blobs(own, shape, 20.0), _blobs(own, shape, 12.0)
    near = far < SHORT_M
    false = near & (odd > 1.0)
    ghost = np.where(odd > 2.0, 0.095 + 0.015 * np.abs(_blobs(own, shape, 60.0)), 0.0)
    ghost = np.where(there, np.float32(0.0), ghost.astype(np.float32))
    half = np.float32(math.sqrt(0.5))
    out = []
    for _ in range(count):
        good = there & ~near & ((keep + holes(rng)) * half > hole_px)
        b = (bend + _blobs(rng, shape, 20.0)) * half
        read = far + shift_px + b * wave_px + _blobs(rng, shape, 0.0) * np.float32(3e-4)
        read = np.where(good, read, ghost)
        out.append(np.where(false, SHORT_M + np.abs(b) * np.float32(1.5e-3), read))
    return [z.astype(np.float32) for z in out]


GROOVES_MM = (-7.5, -1.3, 4.2, 8.1)
"""끝면의 까만 줄 네 개 (가운데에서 옆으로, 12-23 실물 장에서 잰 자리): 로봇이 잡는 홈이다"""
GROOVE_MM = (1.2, 7.6)
"""까만 줄의 너비와 위아래 반 길이"""


def grooves(T: F, half: F, s: float) -> list[F]:
    """블록 T의 s 쪽 끝면에 난 줄마다 네 꼭짓점 (4 × 3, m)."""
    c = T[:3, 3] + T[:3, 0] * s * half[0]
    wide, high = (v * 1e-3 for v in GROOVE_MM)
    out = []
    for at in GROOVES_MM:
        m = c + T[:3, 1] * s * at * 1e-3
        a, b = T[:3, 1] * wide / 2, T[:3, 2] * high
        out.append(np.array([m + a + b, m + a - b, m - a - b, m - a + b]))
    return out


def paint_tower(
    image: NDArray[np.uint8], boxes: Sequence[Cuboid], K: F, T_cam: F, shown: NDArray[np.bool_]
) -> NDArray[np.uint8]:
    """회색이나 색 그림에 블록들을 그려 넣는다: 먼 것부터 면마다 밝기를 달리해 칠하고 모서리를 어둡게 긋는다 (층 사이 줄). 끝면에는 홈의 까만
    줄도 긋는다. shown: 탑이 앞을 가리는 것 없이 보이는 화소."""
    h, w = shown.shape
    layer = np.zeros((h, w), np.uint8)
    T_inv = np.linalg.inv(T_cam)
    eye = T_cam[:3, 3]
    for T, half in sorted(boxes, key=lambda b: -float(np.linalg.norm(b[0][:3, 3] - eye))):
        for axis, light in ((0, 170), (1, 200), (2, 225)):
            for s in (1.0, -1.0):
                n = T[:3, axis] * s
                c = T[:3, 3] + n * half[axis]
                if float(n @ (c - eye)) >= 0.0:
                    continue
                a, b = ((axis + 1) % 3, (axis + 2) % 3)
                ea, eb = T[:3, a] * half[a], T[:3, b] * half[b]
                corners = np.array([c + ea + eb, c + ea - eb, c - ea - eb, c - ea + eb])
                cam = corners @ T_inv[:3, :3].T + T_inv[:3, 3]
                if cam[:, 2].min() <= 0.02:
                    continue
                uv = cam @ K.T
                at = np.rint(uv[:, :2] / uv[:, 2:] * 8.0)
                if np.abs(at).max() > 1e5:
                    continue
                points = at.astype(np.int32)
                cv2.fillConvexPoly(layer, points, light, cv2.LINE_AA, 3)
                for bar in grooves(T, half, s) if axis == 0 else ():
                    seen = (bar @ T_inv[:3, :3].T + T_inv[:3, 3]) @ K.T
                    line = np.rint(seen[:, :2] / seen[:, 2:] * 8.0).astype(np.int32)
                    cv2.fillConvexPoly(layer, line, 60, cv2.LINE_AA, 3)
                cv2.polylines(layer, [points], True, 90, 1, cv2.LINE_AA, 3)
    out = image.copy()
    out[shown] = layer[shown] if image.ndim == 2 else layer[shown][:, None]
    return out


FINGER_LIGHT = 22
"""손가락의 밝기: 까만 부품이다"""


def paint_hand(
    image: NDArray[np.uint8],
    held: bool,
    parts: Sequence[Cuboid],
    K: F,
    T_cam: F,
    front: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """회색 그림에 맨 손을 그려 넣는다: 까만 손가락과, 쥐고 있으면(held, parts의 처음 것) 블록. front: 손이 앞에 보이는 화소."""
    if not parts:
        return image
    label = np.full(front.shape, -1, np.int32)
    render_depth(parts, K, T_cam, front.shape, label)
    out = image
    block = front & (label >= 0) & (label < 3) if held else np.zeros_like(front)
    if held:
        out = paint_tower(out, parts[:1], K, T_cam, block)
    out = out.copy()
    out[front & (label >= 0) & ~block] = FINGER_LIGHT
    return out


SAME_M = 0.02
"""믿는 자리에서 이 안에 있는 가장 가까운 블록이 그 블록이다"""


def no_hand(tcp: F) -> tuple[int | None, list[Cuboid]]:
    """그리지 않는 손."""
    return None, []


def no_bend(tcp: F) -> F:
    """문 것에 휘지 않는 팔."""
    return np.zeros(3)


def same_frame(T: F) -> F:
    """돌림판이 없는 판: 가짜 세상의 좌표가 곧 책상(셀) 좌표다."""
    return T


@dataclass
class ToolWorld:
    """도구 끝과 가짜 세상의 블록: 끝이 블록 끝면을 지나가면 휨이 그 블록의 미끄러지는 휨까지 오르고, 그 뒤로는 블록이
    따라간다. 미끄러지는 휨이 멈춤턱보다 크면 멈춤턱에서부터 단단하게 민다. 물리는 흉내 내지 않는다."""

    blocks: dict[int, F]
    """가짜 세상의 블록 (번호 → 자세 [m]): 여기를 고친다"""
    half: F
    slot_of: Callable[[int], tuple[int, int] | None]
    """블록 번호 → 자리"""
    slips: dict[tuple[int, int], float] = field(default_factory=dict)
    """자리 → 미끄러지는 휨 [mm] (없으면 SLIP_MM)"""
    drags: set[tuple[int, int]] = field(default_factory=set)
    """밀면 위층이 다 같이 가는 자리"""
    arm_off_m: F = field(default_factory=lambda: np.zeros(3))
    """팔이 셈한 자리에서 벗어나 선 양 [m] (셀): 도구와 카메라가 같이 벗어난다"""
    seat_m: F = field(default_factory=lambda: np.zeros(3))
    """도구가 손가락에 어긋나게 물려 끝이 벗어난 양 [m] (도구 x, y, z)"""
    error: Wrong | None = None
    """자세마다 다르게 벗어나는 팔 (`arm_error`)"""
    hand: Callable[[F], tuple[int | None, list[Cuboid]]] = no_hand
    """도구를 쥐지 않은 손: 팔 셈의 끝점 → (든 블록 번호, 손가락과 든 블록의 상자)"""
    bend: Callable[[F], F] = no_bend
    """탑 속의 블록을 문 팔이 그 블록에 눌리거나 끌려 휜 양 [m] (`arm_error.Truth.bend`)"""
    flex_mm: float = 0.0
    tip: F | None = None
    """도구 끝의 실제 자세 [m] (z가 도구 축, 휘지 않았을 때)"""
    rack: Any = None
    """책상의 통과 그 위에 걸친 도구 (`tool_stand.Rack`): 장에 그려진다. 없으면 도구는 사람이 끼워 준다. 통은 책상(셀) 좌표에 있다"""
    desk: Callable[[F], F] = same_frame
    """가짜 세상의 참 자세(탑 좌표) → 책상(셀) 좌표. 돌림판 위의 판에서는 판이 정말 돈 만큼 다르다 (`tower_table.true_turn`): 통은
    판을 따라 돌지 않는다"""

    def there(self, T: F, tcp: F) -> F:
        """팔 셈의 끝점 tcp에 섰을 때, 셈한 자세 T(끝점, 카메라, 도구 끝, 믿는 블록)가 실제로 있는 자리."""
        out = T.copy() if self.error is None else self.error.motion(tcp) @ T
        out[:3, 3] += self.arm_off_m + self.bend(tcp)
        return out

    def apart(self, believed: Mapping[tuple[int, int], F], tcp: F) -> F | None:
        """팔 셈의 끝점 tcp에 섰을 때, 블록들이 믿는 자리(believed)에서 벗어나 보여야 하는 양 [m, 셀]: 가까이서 잰 값의 참값. 믿는 자리마다 가장
        가까운 진짜 블록과 견준다."""
        held, _ = self.hand(tcp)
        there = [T[:3, 3] for i, T in self.blocks.items() if i != held]
        off = []
        for B in believed.values():
            ways = [at - B[:3, 3] for at in there]
            near = min(ways, key=lambda v: float(np.linalg.norm(v)), default=None)
            if near is not None and np.linalg.norm(near) < SAME_M:
                off.append(near - (self.there(B, tcp) - B)[:3, 3])
        return np.median(off, axis=0) if off else None

    def eye(self, T_cam: F, tcp: F) -> F:
        """팔 셈의 카메라 자리 T_cam일 때 실제 카메라 자리."""
        eye = self.there(T_cam, tcp)
        if self.error is not None:
            eye[:3, :3] = eye[:3, :3] @ self.error.tilt
        return eye

    def move(self, tip: F, tcp: F | None = None) -> None:
        """팔 셈으로 도구 끝이 tip에 왔다 (끝점은 tcp)."""
        tip = self.there(tip, tip if tcp is None else tcp)
        tip[:3, 3] += tip[:3, :3] @ self.seat_m
        self.tip = tip
        self.flex_mm = 0.0
        for i, T in self.blocks.items():
            along = float(T[:3, 0] @ tip[:3, 2])
            if abs(along) < 0.95:
                continue
            d = T[:3, 0] * np.sign(along)  # 비튼 도구로 밀어도 블록은 제 길이 방향으로 미끄러진다
            p = np.linalg.inv(T)[:3, :3] @ (tip[:3, 3] - T[:3, 3])
            depth = (float(p[0]) * np.sign(along) + self.half[0]) * 1e3
            if abs(p[1]) > self.half[1] or abs(p[2]) > self.half[2]:
                continue
            if not 0.0 < depth < 2e3 * self.half[0]:
                continue
            key = self.slot_of(i)
            slip = min(self.slips.get(key, SLIP_MM) if key is not None else SLIP_MM, STOP_MM)
            self.flex_mm = min(depth, slip)
            gone = depth - slip
            if gone > 0.0:
                z = float(T[2, 3])
                for j, B in list(self.blocks.items()):
                    if j == i or (key in self.drags and float(B[2, 3]) > z + 5e-3):
                        moved = B.copy()
                        moved[:3, 3] += d * gone * 1e-3
                        self.blocks[j] = moved
            return


def drawn_slips(
    layers: int, seed: int
) -> tuple[dict[tuple[int, int], float], set[tuple[int, int]]]:
    """실물처럼 뽑은 가짜 탑: 자리마다 미끄러지는 휨 [mm]과, 밀면 위층이 같이 가는 자리."""
    rng = np.random.default_rng(seed + 3000)
    slips, drags = {}, set()
    for key in ((k, i) for k in range(1, layers + 1) for i in (-1, 0, 1)):
        tight = rng.random() < TIGHT_SHARE
        slips[key] = float(max(rng.normal(TIGHT_MM, 0.2), 0.8) if tight else rng.uniform(0.05, 0.4))
        if tight:
            drags.add(key)
    return slips, drags


def tool_view(
    world: ToolWorld,
    K: F,
    eye: F,
    shape: tuple[int, int] = (720, 1280),
    tcp: F | None = None,
    label: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """실제 카메라 자리 eye에서 본 탑과 도구(쥐지 않았으면 손가락과 든 블록)의 깊이, 그리고 탑이 보이는 화소. label은 `render_depth`와 같고
    도구에 가린 곳은 -1이다."""
    held: int | None = None
    parts: list[Cuboid] = []
    if world.tip is not None:
        for size, back in (((8.0, 8.0, 45.0), 22.5), ((73.0, 8.0, 52.0), 71.0)):
            P = world.tip.copy()
            P[:3, 3] -= P[:3, 2] * back * 1e-3
            parts.append((P, np.asarray(size) / 2e3))
    elif tcp is not None:
        held, parts = world.hand(tcp)
    blocks = [(T, world.half) for i, T in world.blocks.items() if i != held]
    tower = render_depth(blocks, K, eye, shape, label)
    out, shown = tower, tower > 0.0
    if world.rack is not None:
        # 통과 걸친 도구: 탑의 면처럼 면마다 다르게 읽힌다 (면 번호는 탑의 블록들 뒤에 잇는다)
        faces = np.full(shape, -1, np.int32)
        rack = render_depth(world.rack.cuboids(), K, world.desk(eye), shape, faces)
        world.rack.faces(faces)
        front = (rack > 0.0) & ((out == 0.0) | (rack < out))
        if label is not None:
            label[front] = faces[front] + 3 * len(blocks)
        out, shown = np.where(front, rack, out), shown & ~front
    if not parts:
        return out.astype(np.float32), shown
    tool = render_depth(parts, K, eye, shape)
    front = (tool > 0.0) & ((out == 0.0) | (tool < out))
    if label is not None:
        label[front] = -1
    return np.where(front, tool, out).astype(np.float32), shown & ~front


RACK_LIGHT = ((150, 185, 215), (30, 40, 55))
"""가짜 장에 그리는 걸친 도구와 통의 밝기: 면이 보는 축마다 (도구는 밝은 플라스틱, 통은 까만 쇠 그물)"""


def paint_rack(
    image: NDArray[np.uint8], rack: Any, K: F, T_cam: F, clean: NDArray[np.float32]
) -> NDArray[np.uint8]:
    """회색이나 색 그림에 통과 걸친 도구를 그려 넣는다. clean: 그 자리에서 본 깊이 (앞에 다른 것이 있는 화소는 그리지 않는다)."""
    boxes = rack.cuboids()
    faces = np.full(clean.shape, -1, np.int32)
    depth = render_depth(boxes, K, T_cam, clean.shape, faces)
    front = (depth > 0.0) & (np.abs(depth - clean) < 1e-6)
    tool, cup = (np.take(tones, faces % 3) for tones in RACK_LIGHT)
    light = np.where(faces // 3 < rack.walls, cup, tool)[front].astype(np.uint8)
    out = image.copy()
    out[front] = light if image.ndim == 2 else light[:, None]
    return out


BEHIND_LIGHT = 45.0
"""탑 뒤로 보이는 방의 밝기"""


class FakeSight:
    """시뮬레이션 리허설의 장: 렌즈와 손-눈은 캘리브레이션 값 파일, 링크 자세는 시뮬레이션 로봇의 상태."""

    def __init__(
        self,
        world: ToolWorld,
        values_file: Path,
        links: Callable[[], object],
        j6: Callable[[], float],
        mode: str = "1280x720@5+ir",
        marks: bool = True,
        tcp: Callable[[], F] | None = None,
        tower: int = 0,
    ) -> None:
        from horibot_bus import bus

        from jenga_perception.hold import lens_matrix

        doc = json.loads(values_file.read_text(encoding="utf-8"))
        self.values = bus.CameraValues.model_validate(doc.get("values", doc))
        self.K = np.asarray(lens_matrix(self.values, mode), float)
        self.world = world
        self.links = links
        self.tcp = tcp
        """팔 셈의 끝점"""
        self.j6 = j6
        self.marks = marks
        """거짓이면 표식이 칠해지지 않은 도구다 (깊이로만 보는 길을 리허설한다)"""
        self.rng = np.random.default_rng(tower)
        self.tower = tower
        """면마다 통째로 벗어나 읽히는 양을 정하는 수 (`like_real`)"""
        self.n = 0

    def shots(self, count: int, tag: str) -> Shots:
        from horibot_bus.calibration import camera_from_links

        T_cam = np.asarray(camera_from_links(self.links(), self.values), float)  # type: ignore[arg-type]
        tcp = T_cam if self.tcp is None else self.tcp()
        eye = self.world.eye(T_cam, tcp)
        label = np.full((720, 1280), -1, np.int32)
        clean, tower = tool_view(self.world, self.K, eye, tcp=tcp, label=label)
        held, hand = self.world.hand(tcp)
        bare = self.world.tip is None
        blocks: list[Cuboid] = [
            (T, self.world.half) for i, T in self.world.blocks.items() if i != held
        ]
        priors = MARKS_HELD.of(fr.load_priors(self.j6()))
        images = []
        for _ in range(count):
            self.n += 1
            plain = fr.synth(
                priors,
                deflection_mm=self.world.flex_mm,
                seed=self.n,
                inked=self.marks,
            )
            if bare:
                noise = self.rng.normal(BEHIND_LIGHT, 1.5, plain.shape)
                plain = np.clip(noise, 0, 255).astype(np.uint8)
            image = paint_tower(plain, blocks, self.K, eye, tower)
            if bare:
                image = paint_hand(
                    image, held is not None, hand, self.K, eye, (clean > 0.0) & ~tower
                )
            if self.world.rack is not None:
                image = paint_rack(image, self.world.rack, self.K, self.world.desk(eye), clean)
            images.append(image)
        depths = like_real(clean, label, self.rng, count, self.tower)
        return Shots(tuple(images), tuple(depths), self.K, T_cam, 0)

    def exposure(self, us: float, gain: float = GAIN) -> None:
        pass
