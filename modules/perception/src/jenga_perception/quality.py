"""장이 잘 보였나 (2026-12-11, jenga CLAUDE.md "큰 방향" 2번): 판단이 다시 보기와 그 방식(거리·각도·노출·장 수)을
고르는 재료다.

장면(트윈) 블록을 찍은 때의 카메라 자세로 장에 그려(`horilab_vision.render`, 가림 포함) 그 화소에서 잰다.
1. 깊이가 읽힌 몫.
2. 잰 깊이가 그린 면에서 match 안인 몫(맞는 몫)과, 맞는 화소에서 잰 깊이 − 트윈 깊이의 가운데 값.
3. 왼쪽 눈 영상이 하얗게 날아간(250 이상) 몫.
4. 그린 면까지 카메라 z의 가운데 값.
장면이 없으면(먼 보기) 인식이 블록으로 본 화소에서 1, 3과 잰 깊이의 가운데 값만 낸다.

2026-12-10 톡 판의 장으로 잰 값 (jenga `build/loop-2026-12-11/quality_replay.py`): 맞는 몫이 먼 보기 여섯 장(탑까지
230 mm 넘게) 86 ~ 94 %, 팔 톡 자세(99 mm) 30 %, 그리퍼 톡 자세 셋(83 mm) 1 ~ 2 %다. 하얗게 날아간 몫은 이 둘을
가르지 못했다 (먼 보기 32 ~ 77 %, 그리퍼 톡 20 ~ 22 %).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from horilab_vision.render import Block, render
from horilab_vision.render import Camera as RenderCamera
from jenga_msgs import SeenQuality

WASHED = 250
"""왼쪽 눈 영상이 이 값 넘게 밝으면 하얗게 날아간 화소다"""


def measure(
    gray: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    reference: np.ndarray | None = None,
    match: float = 0.03,
) -> SeenQuality:
    """mask 화소의 잘 보였나. gray는 왼쪽 눈 영상, depth는 잰 깊이 [m] (0은 없음), reference는 화소마다 트윈 면까지
    카메라 z [m] (없는 곳 inf)."""
    n = int(mask.sum())
    if n == 0:
        return SeenQuality(pixels=0, depth_read=0.0, washed=0.0)
    d = depth[mask].astype(np.float64)
    read = d > 0
    washed = float((gray[mask] >= WASHED).mean())
    if reference is None:
        return SeenQuality(
            pixels=n,
            depth_read=float(read.mean()),
            washed=washed,
            distance_mm=float(np.median(d[read]) * 1000) if read.any() else None,
        )
    r = reference[mask].astype(np.float64)
    diff = d - r
    near = read & (np.abs(diff) < match)
    return SeenQuality(
        pixels=n,
        depth_read=float(read.mean()),
        depth_match=float(near.mean()),
        depth_offset_mm=float(np.median(diff[near]) * 1000) if near.any() else None,
        washed=washed,
        distance_mm=float(np.median(r) * 1000),
    )


def twin_quality(
    gray: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    T_cam: np.ndarray,
    blocks: Sequence[np.ndarray],
    half: np.ndarray,
    match: float,
) -> SeenQuality:
    """장면 블록(자세 4×4, m)을 카메라 자세(카메라 → 셀) T_cam으로 그린 화소의 잘 보였나. 블록이 장에 없으면 화소
    0이다."""
    boxes = [Block(np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)) for T in blocks]
    drawn = render(boxes, np.asarray(half, float), RenderCamera(T_cam, K), gray.shape[:2])
    if drawn.depth is None:
        return measure(gray, depth, np.zeros(gray.shape[:2], bool))
    return measure(gray, depth, np.isfinite(drawn.depth), drawn.depth, match)
