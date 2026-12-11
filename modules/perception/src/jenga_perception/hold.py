"""버티기 하나의 장들 (0006의 2의 1): 팔이 보는 자세에 선 동안 받은 잇단 장과 그때의 카메라 자리.

- 실물 (`bus_hold`): horibot 카메라 모듈에 "가라앉은 뒤의 장 n개"(깊이, 왼쪽 눈 영상)를 묻고(horibot 0053의 3),
  찍은 때의 카메라 자리를 캘리브레이션 도우미로 셈한다 (로봇 상태의 링크 5 × 값 묶음의 손-눈, horibot 0054의 5). 그
  자리를 깊이의 책상 평면으로 고치고 값 묶음의 남은 어긋남 표를 더한다. 고친 양이 한계를 넘으면(`fix.too_large`)
  그 버티기로 계획을 내지 않는다 (jenga CLAUDE.md). 버티기마다 책상 관측을 낸다 (`observe_plane`).
- 기록 다시 틀기 (`recorded_hold`): 기록한 판 폴더의 장 (2026-12-05 사진 판의 poses 꼴).
- 왼쪽 눈 영상은 카메라 모듈의 무손실 기록과 지난 도구(d405_view)와 같은 셈(OpenCV의 UYVY → BGR)으로 바꾼다: 배운
  모델이 본 사진과 같아야 한다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from horibot_bus import bus
from horibot_bus.calibration import Calibration, CameraPose, TableFix, plane_seen
from horibot_bus.camera import Camera, ExposureCondition, Plane

from horilab_vision.table import Plane as TablePlane
from horilab_vision.table import table_plane

STAMP = re.compile(r"(\d{10,})")  # 장 이름의 시각 [ms]
DEPTH_SCALE_M = 1e-4  # D405 깊이 한 칸 (머리에 없을 때)


@dataclass(frozen=True)
class Hold:
    images: tuple[np.ndarray, ...]  # 왼쪽 눈 영상 (BGR, 깊이와 같은 화소)
    depths: tuple[np.ndarray, ...]  # 깊이 [m]
    K: np.ndarray  # 깊이와 왼쪽 눈 영상이 같이 쓰는 렌즈 값 (3×3)
    T_cam: np.ndarray  # 카메라 → 셀 (4×4)
    t_ms: int  # 가운데 장의 때
    frames: tuple[str, ...]  # 장 이름 (판 기록에 남긴다)


class HoldError(RuntimeError):
    """버티기의 장을 다 받지 못했다 (까닭)."""


@dataclass(frozen=True)
class LiveHold:
    """버스로 받은 버티기: 장(카메라 자리는 책상 평면으로 고친 것)과 그 고침."""

    hold: Hold
    arm: CameraPose
    """팔이 셈한 카메라 자리와 쓴 값 묶음, 그때의 관절 각"""
    plane: TablePlane
    """깊이의 책상 평면 (카메라 좌표)"""
    fix: TableFix
    """책상 평면 고침: 고친 양, 더한 남은 어긋남 표의 줄, 한계를 넘었는지"""
    frame: int
    """가운데 장의 카메라 모듈 장 번호"""
    captured_ms: float
    """가운데 장의 찍은 때 (버스 시각)"""
    mode: str | None
    """카메라 모드"""


def middle[T](items: Sequence[T], count: int) -> list[T]:
    """가운데 둘레의 count개."""
    if len(items) <= count:
        return list(items)
    start = (len(items) - count) // 2
    return list(items[start : start + count])


def recorded_hold(
    poses: dict[str, Any],
    hold: dict[str, Any],
    count: int,
    locate: Callable[[str], Path] = Path,
) -> Hold:
    """기록한 판의 버티기 하나. hold["frames"]는 색 장의 경로이고, 왼쪽 눈 영상과 깊이는 그 옆의 _infrared, _depth다.
    렌즈는 poses["lens"]["1280x720"]["Kd"](깊이와 왼쪽 눈이 같은 값), 깊이 눈금은 poses["depth_scale"]이다."""
    images, depths, names = [], [], []
    for color in middle(hold["frames"], count):
        image = cv2.imread(str(locate(color.replace("_color", "_infrared"))), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(locate(color.replace("_color", "_depth"))), cv2.IMREAD_UNCHANGED)
        if image is None or raw is None:
            raise FileNotFoundError(f"장을 읽지 못했다: {color}")
        images.append(image)
        depths.append(raw.astype(np.float32) * float(poses["depth_scale"]))
        names.append(color.replace("\\", "/").rpartition("/")[2].replace("_color", ""))
    found = STAMP.search(names[len(names) // 2])
    return Hold(
        images=tuple(images),
        depths=tuple(depths),
        K=np.array(poses["lens"]["1280x720"]["Kd"], float),
        T_cam=np.array(hold["T_cam"], float),
        t_ms=int(found.group(1)) if found else 0,
        frames=tuple(names),
    )


def depth_of(plane: Plane) -> np.ndarray:
    """깊이 흐름(Z16) → 깊이 [m]."""
    head = plane.head
    raw = np.frombuffer(plane.data, dtype="<u2").reshape(head.height, head.width)
    scale = head.depth_scale_m if head.depth_scale_m is not None else DEPTH_SCALE_M
    return raw.astype(np.float32) * np.float32(scale)


def image_of(plane: Plane) -> np.ndarray:
    """왼쪽 눈 영상 흐름 → BGR (UYVY는 카메라 모듈의 무손실 기록과 같은 셈, 기록 재생은 BGR8 그대로)."""
    head = plane.head
    data = np.frombuffer(plane.data, dtype=np.uint8)
    if head.format == bus.PixelFormat.uyvy:
        return np.asarray(
            cv2.cvtColor(data.reshape(head.height, head.width, 2), cv2.COLOR_YUV2BGR_UYVY),
            dtype=np.uint8,
        )
    if head.format == bus.PixelFormat.bgr8:
        return data.reshape(head.height, head.width, 3).copy()
    raise HoldError(f"왼쪽 눈 영상이 {head.format} 꼴이다 (UYVY나 BGR8을 바란다)")


def lens_matrix(values: bus.CameraValues, mode: str | None, stream: str = "depth") -> np.ndarray:
    """값 묶음의 렌즈 값 (그 모드, 그 흐름)."""
    for lens in values.lenses:
        if lens.mode == mode and lens.stream == stream:
            v = lens.lens
            return np.array([[v.fx, 0.0, v.cx], [0.0, v.fy, v.cy], [0.0, 0.0, 1.0]])
    raise HoldError(f"값 묶음 {values.fingerprint}에 {mode}의 {stream} 렌즈 값이 없다")


def bus_hold(
    camera: Camera,
    calibration: Calibration,
    *,
    after_ms: float | None,
    count: int,
    tag: str,
    exposure: ExposureCondition | None = None,
    timeout_ms: int | None = None,
) -> LiveHold:
    """버티기 하나를 버스로 받는다: `after_ms`(가라앉은 창의 시작 + 노출의 반 + 10 ms, None이면 물은 때) 뒤의 장
    `count`개."""
    frames = camera.frames(
        count,
        after_ms=after_ms,
        streams=["depth", "left"],
        exposure=exposure,
        timeout_ms=timeout_ms,
        tag=tag,
    )
    if not frames:
        raise HoldError("장이 오지 않았다")
    images, depths = [], []
    for frame in frames:
        depth, left = frame.planes.get("depth"), frame.planes.get("left")
        if depth is None or left is None:
            raise HoldError(
                f"장 {frame.frame}: 깊이와 왼쪽 눈 영상이 다 오지 않았다 ({sorted(frame.planes)})"
            )
        depths.append(depth_of(depth))
        images.append(image_of(left))
    center = frames[len(frames) // 2]
    mode = center.planes["depth"].head.mode
    arm = calibration.pose_at(camera.camera, center.captured_ms)
    K = lens_matrix(arm.values, mode)
    plane = table_plane(depths, K, arm.camera)
    fix = calibration.fix(arm, plane.n, plane.d)
    hold = Hold(
        images=tuple(images),
        depths=tuple(depths),
        K=K,
        T_cam=fix.camera,
        t_ms=round(center.captured_ms),
        frames=tuple(str(frame.frame) for frame in frames),
    )
    return LiveHold(hold, arm, plane, fix, center.frame, center.captured_ms, mode)


def observe_plane(
    calibration: Calibration, live: LiveHold, *, tag: str, span: int | None = None
) -> bus.Observation:
    """버티기의 책상 관측을 낸다 (horibot 0054의 6의 `plane`)."""
    seen = plane_seen(live.fix, live.plane.n, live.plane.d, live.plane.inliers)
    return calibration.observe(
        live.arm, seen, frame=live.frame, captured_ms=live.captured_ms, tag=tag, span=span
    )
