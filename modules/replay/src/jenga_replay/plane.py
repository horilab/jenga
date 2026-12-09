"""버티기의 장들을 한 장으로 모으는 셈 (걸음 0의 견줌). 판에서 도는 보기 v1은 장 하나로 잰다 (0003의 9의 걸음 1).
평면 펴기는 `horilab_vision.plane`이다."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import cv2
import numpy as np


def median_gray(images: Sequence[np.ndarray]) -> np.ndarray:
    """장들의 회색 영상 가운데 값 (uint8)."""
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im for im in images]
    if len(gray) == 1:
        return gray[0]
    return np.median(np.stack(gray), axis=0).astype(np.uint8)


def median_depth(depths: Sequence[np.ndarray]) -> np.ndarray:
    """장들의 깊이 가운데 값 [m], 0은 없음 (0은 빼고)."""
    if len(depths) == 1:
        return depths[0].astype(np.float32)
    s = np.stack(list(depths)).astype(np.float32)
    s[s <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(s, axis=0)
    return np.nan_to_num(m, nan=0.0).astype(np.float32)
