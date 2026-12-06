"""버티기 하나의 장들 (0006의 2의 1): 팔이 보는 자세에 선 동안 받은 잇단 장과 그때의 카메라 자리.

실물에서는 카메라 모듈이 버스로 내는 장을 모은다 (R1 전에 잇는다). 지금은 기록한 판 폴더의 장을 다시 튼다
(`recorded_hold`: 2026-12-05 사진 판의 poses 꼴).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

STAMP = re.compile(r"(\d{10,})")  # 장 이름의 시각 [ms]


@dataclass(frozen=True)
class Hold:
    images: tuple[np.ndarray, ...]  # 왼쪽 눈 영상 (BGR, 깊이와 같은 화소)
    depths: tuple[np.ndarray, ...]  # 깊이 [m]
    K: np.ndarray  # 깊이와 왼쪽 눈 영상이 같이 쓰는 렌즈 값 (3×3)
    T_cam: np.ndarray  # 카메라 → 셀 (4×4)
    t_ms: int  # 가운데 장의 때
    frames: tuple[str, ...]  # 장 이름 (판 기록에 남긴다)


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
