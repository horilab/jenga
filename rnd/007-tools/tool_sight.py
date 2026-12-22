"""도구를 든 손목 카메라의 장 (갈래 007, 2026-12-22): 실물(카메라 모듈과 캘리브레이션)이나 가짜(시뮬레이션 리허설).

가짜 장은 가짜 세상의 블록과 도구를 실제 렌즈·손-눈 값의 카메라 자리에서 그린 깊이와, 휨만큼 덩이 줄을 옮겨 그린 표식
영상이다. 읽는 코드(`flex_read`, `tower_feel`)는 실물과 같은 것을 쓴다.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import flex_read as fr  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
GAIN = 16.0
MARKS_SHIFT_PX = (11.0, -7.0)
"""가짜 장의 표식을 셈한 자리에서 옮기는 양: 실물에서 어긋날 것을 흉내 낸다"""
STOP_MM = 3.0
"""도구의 멈춤턱"""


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
        from horibot_bus.camera import Camera

        assert isinstance(self.camera, Camera)
        self.camera.control(exposure=bus.ExposureFixed(exposure_us=us, gain=gain))


# ---- 가짜 ----

Cuboid = tuple[F, F]
"""(자세 4×4 [m], 반 크기 3 [m])"""


def render_depth(
    boxes: Sequence[Cuboid], K: F, T_cam: F, shape: tuple[int, int] = (720, 1280)
) -> NDArray[np.float32]:
    """상자들의 깊이 [m] (없으면 0): 카메라를 보는 면마다 화소의 평면 깊이를 셈해 가까운 것을 남긴다."""
    h, w = shape
    z = np.full(shape, np.inf)
    T_inv = np.linalg.inv(T_cam)
    for T, half in boxes:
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
                window[yy, xx] = np.minimum(window[yy, xx], depth)
    return np.where(np.isfinite(z), z, 0.0).astype(np.float32)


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
    """자리 → 미끄러지는 휨 [mm] (없으면 1.0)"""
    drags: set[tuple[int, int]] = field(default_factory=set)
    """밀면 위층이 다 같이 가는 자리"""
    flex_mm: float = 0.0
    tip: F | None = None
    """도구 끝 자세 [m] (z가 도구 축, 휘지 않았을 때)"""

    def move(self, tip: F) -> None:
        """도구 끝이 tip에 왔다."""
        self.tip = tip
        self.flex_mm = 0.0
        d = tip[:3, 2]
        for i, T in self.blocks.items():
            along = float(T[:3, 0] @ d)
            if abs(along) < 0.99:
                continue
            p = np.linalg.inv(T)[:3, :3] @ (tip[:3, 3] - T[:3, 3])
            depth = (float(p[0]) * np.sign(along) + self.half[0]) * 1e3
            if abs(p[1]) > self.half[1] or abs(p[2]) > self.half[2]:
                continue
            if not 0.0 < depth < 2e3 * self.half[0]:
                continue
            key = self.slot_of(i)
            slip = min(self.slips.get(key, 1.0) if key is not None else 1.0, STOP_MM)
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
    ) -> None:
        from horibot_bus import bus

        from jenga_perception.hold import lens_matrix

        doc = json.loads(values_file.read_text(encoding="utf-8"))
        self.values = bus.CameraValues.model_validate(doc.get("values", doc))
        self.K = np.asarray(lens_matrix(self.values, mode), float)
        self.world = world
        self.links = links
        self.j6 = j6
        self.marks = marks
        """거짓이면 표식이 칠해지지 않은 도구다 (깊이로만 보는 길을 리허설한다)"""
        self.rng = np.random.default_rng(0)
        self.n = 0

    def shots(self, count: int, tag: str) -> Shots:
        from horibot_bus.calibration import camera_from_links

        T_cam = np.asarray(camera_from_links(self.links(), self.values), float)  # type: ignore[arg-type]
        boxes: list[Cuboid] = [(T, self.world.half) for T in self.world.blocks.values()]
        tip = self.world.tip
        if tip is not None:
            for size, back in (((8.0, 8.0, 45.0), 22.5), ((73.0, 8.0, 52.0), 71.0)):
                P = tip.copy()
                P[:3, 3] -= tip[:3, 2] * back * 1e-3
                boxes.append((P, np.asarray(size) / 2e3))
        clean = render_depth(boxes, self.K, T_cam)
        priors = fr.load_priors(self.j6())
        images, depths = [], []
        for _ in range(count):
            self.n += 1
            images.append(
                fr.synth(
                    priors,
                    deflection_mm=self.world.flex_mm,
                    shift=MARKS_SHIFT_PX,
                    seed=self.n,
                    inked=self.marks,
                )
            )
            noise = self.rng.normal(0.0, 0.5e-3, clean.shape).astype(np.float32)
            keep = self.rng.random(clean.shape) > 0.2
            depths.append(np.where((clean > 0) & keep, clean + noise, 0.0).astype(np.float32))
        return Shots(tuple(images), tuple(depths), self.K, T_cam, 0)

    def exposure(self, us: float, gain: float = GAIN) -> None:
        pass
