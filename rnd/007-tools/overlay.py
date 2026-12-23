"""지금 장에 로봇이 믿는 것을 겹쳐 그린다 (갈래 007, 2026-12-23): 곁(Claude)이 사진 한 장으로 어디가 얼마나 어긋났는지 보게 한다.

- 노랑: 믿는 자리의 블록이 카메라를 보는 면. 지금 건드리는 블록은 굵다.
- 초록: 가까이서 잰 만큼 옮긴 자리. 사진 속 블록에 겹치면 바로 잰 것이다. 노랑과 겹치면 (벗어남 0) 초록만 보인다.
- 빨강: 팔 셈의 도구 끝(십자)과 도구 축의 앞뒤 20 mm.
- 하늘색 자: 건드리는 블록의 면 가운데에서 side+(미는 쪽을 보고 왼쪽)와 up+로 20 mm, 가운데 금이 10 mm다.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
Slot = tuple[int, int]

YELLOW, GREEN, RED, BLUE = (0, 220, 255), (0, 230, 0), (0, 0, 255), (255, 190, 0)
NEAR_LAYERS = 3
"""건드리는 층에서 이만큼 안의 블록만 그린다"""
RULER_MM = (10.0, 20.0)
UP = np.array([0.0, 0.0, 1.0])
FAR_PX = 2e4


def pixels(points: F, K: F, T_cam: F) -> F | None:
    """점들(n×3, 셀 [m])이 오는 화소. 카메라 바로 앞이나 뒤의 점이 있으면 없다."""
    T = np.linalg.inv(T_cam)
    cam = points @ T[:3, :3].T + T[:3, 3]
    if cam[:, 2].min() < 0.03:
        return None
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    return uv if np.abs(uv).max() < FAR_PX else None


def face_of(T: F, half_m: F, eye: F) -> tuple[F, F, int]:
    """블록이 카메라(eye)를 가장 마주 보는 면: 가운데, 네 모서리, 면이 보는 축 (0 길이, 1 폭, 2 두께)."""
    best: tuple[float, int, float] | None = None
    for axis in range(3):
        for s in (1.0, -1.0):
            n = T[:3, axis] * s
            c = T[:3, 3] + n * half_m[axis]
            look = eye - c
            toward = float(n @ look) / float(np.linalg.norm(look))
            if best is None or toward > best[0]:
                best = (toward, axis, s)
    assert best is not None
    _, axis, s = best
    c = T[:3, 3] + T[:3, axis] * s * half_m[axis]
    a, b = (axis + 1) % 3, (axis + 2) % 3
    ea, eb = T[:3, a] * half_m[a], T[:3, b] * half_m[b]
    return c, np.array([c + ea + eb, c + ea - eb, c - ea - eb, c - ea + eb]), axis


def front(T: F, half_m: F, K: F, T_cam: F) -> F | None:
    """블록이 카메라를 마주 보는 면의 네 모서리 화소."""
    return pixels(face_of(T, half_m, T_cam[:3, 3])[1], K, T_cam)


def shown(blocks: Mapping[Slot, F], half_m: F, T_cam: F, key: Slot | None) -> list[Slot]:
    """그릴 블록: 건드리는 층 가까이의 것. 긴 옆면이 보이는 층은 맨 앞 블록만 보인다."""
    eye, out = T_cam[:3, 3], []
    for layer in sorted({k for k, _ in blocks}):
        if key is not None and abs(layer - key[0]) > NEAR_LAYERS:
            continue
        faces = {
            k: (float((c - eye) @ T_cam[:3, 2]), axis)
            for k, T in blocks.items()
            if k[0] == layer
            for c, _, axis in (face_of(T, half_m, eye),)
        }
        if all(axis == 1 for _, axis in faces.values()):
            out.append(min(faces, key=lambda k: faces[k][0]))
        else:
            out += [k for k, (_, axis) in faces.items() if axis != 1]
    return out


def draw(
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    key: Slot | None,
    off_m: F,
    tip: F | None,
    text: str = "",
) -> NDArray[np.uint8]:
    """image: 찍은 장, T_cam: 카메라 → 셀 (팔 셈), blocks: 믿는 블록 자세, key: 건드리는 블록, off_m: 탑이 벗어나 보이는 양, tip: 팔 셈의
    도구 끝 (z가 도구 축)."""
    flat = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    low, high = (float(v) for v in np.percentile(flat, (1.0, 99.0)))
    gain = 255.0 / (high - low) if 5.0 < high - low < 120.0 else 1.0  # 어두운 장은 밝혀 그린다
    shift = -low * gain if gain != 1.0 else 0.0
    out = np.clip(flat.astype(np.float32) * gain + shift, 0, 255).astype(np.uint8)

    def polygon(points: F | None, color: tuple[int, int, int], thick: int) -> None:
        if points is not None:
            at = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [at], True, color, thick, cv2.LINE_AA)

    for k in shown(blocks, half_m, T_cam, key):
        moved = blocks[k].copy()
        moved[:3, 3] += off_m
        thick = 2 if k == key else 1
        polygon(front(blocks[k], half_m, K, T_cam), YELLOW, thick)
        polygon(front(moved, half_m, K, T_cam), GREEN, thick)
    if key is not None and key in blocks:
        c, _, _ = face_of(blocks[key], half_m, T_cam[:3, 3])
        look = T_cam[:3, 2] * (1.0, 1.0, 0.0)
        axis = max((blocks[key][:3, a] * s for a in (0, 1) for s in (1.0, -1.0)), key=look.dot)
        for way, name in ((np.cross(UP, axis), "side+"), (UP, "up+")):
            ends = pixels(
                np.array([c + off_m + way * mm * 1e-3 for mm in (0.0, *RULER_MM)]), K, T_cam
            )
            if ends is None:
                continue
            a, half, b = (tuple(int(v) for v in np.rint(p)) for p in ends)
            cv2.line(out, a, b, BLUE, 1, cv2.LINE_AA)
            cv2.circle(out, half, 3, BLUE, -1)
            cv2.putText(out, name, (b[0] + 4, b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLUE, 1)
    if tip is not None:
        line = pixels(
            np.array([tip[:3, 3] + tip[:3, 2] * mm * 1e-3 for mm in (-20, 0, 20)]), K, T_cam
        )
        if line is not None:
            a, at, b = (tuple(int(v) for v in np.rint(p)) for p in line)
            cv2.line(out, a, b, RED, 1, cv2.LINE_AA)
            cv2.drawMarker(out, at, RED, cv2.MARKER_CROSS, 18, 2)
    if text:
        cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def save(file: Path, image: NDArray[np.uint8]) -> None:
    """한글이 든 자리에도 쓴다 (cv2.imwrite는 윈도에서 못 쓰고도 말하지 않는다)."""
    done, data = cv2.imencode(file.suffix, image)
    if not done:
        raise RuntimeError(f"그림을 못 만들었다: {file.name}")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data.tobytes())
