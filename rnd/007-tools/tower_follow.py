"""문 블록의 바로 위아래층 블록이 문 때보다 얼마나 나와 있나 (갈래 007, 2026-12-28).

`tower_grip.Around`는 앞 장과 견준 걸음을 더해 갔다. 한 걸음에 6.5 mm보다 멀리 가면 (7 mm를 도로 넣을 때) 견주지 못해 그만큼이 빠지고, 그 뒤로는
블록을 엉뚱한 데서 찾는다. 12-27 실물 판에서 도로 넣은 뒤로 위층의 바깥·가운데 블록이 한 번도 안 읽혔고, 손이 뜬 양은 걸음마다 쌓여 -4.2 mm로 적혔다
(처음 장에 견줘 다시 재면 -0.5 mm쯤 더 내려간 것이다). 그 장들을 펴서 보면 위층의 가운데와 안쪽 블록은 당길 때마다 3 mm쯤 같이 나왔다 도로 들어갔고,
바깥 블록은 첫 당기기에 4 mm 나온 채 남아 있었다.

여기서는 더하지 않는다. 끝면을 반듯하게 펴서(가로 = 당기는 쪽, 세로 = 위) 문 뒤의 첫 장과 마지막으로 읽힌 장 가운데 더 잘 맞는 것으로, 처음 자리에서
FAR_MM까지 넓게 찾는다. 홈 무늬는 되풀이되므로 둘째로 잘 맞는 자리보다 뚜렷이 나아야 믿는다. 멀리 당기면 가운데 블록이 장 밖으로 나가고 그 자리에
바깥 블록이 보이는데 (12-27 실물, 31 mm), 안쪽 블록은 바깥 블록을 지나갈 수 없으니 그렇게 읽힌 것은 버린다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
Key = tuple[int, int]

MM = 1e-3
PX = 6.0
"""펴서 볼 때 1 mm의 화소"""
HALF_MM = (11.5, 7.0)
"""끝면(25 × 18 mm)에서 볼 넓이의 반: 모서리는 뺀다"""
FAR_MM, IN_MM, UP_MM = 14.0, 4.0, 3.0
"""처음 자리에서 당기는 쪽으로, 반대쪽으로, 위아래로 찾는 데까지"""
PIECE_MM = (23.0, 15.0)
"""맞춰 볼 조각의 폭: 끝면 전체, 그리고 한쪽이 장 밖이거나 가렸을 때의 좁은 것 (홈 셋이 들어온다)"""
LEAST_MM = (11.0, 4.0)
"""이보다 좁거나 낮게 보이면 읽지 않는다. 좁으면 홈이 하나둘뿐이라 어느 홈인지 모른다"""
SPARE_MM = 1.0
"""장의 끝에 잘린 쪽에서 위아래로 이만큼 움직인 것까지는 찾게, 조각을 그만큼 낮게 자른다"""
FROM_PX = 450
"""이 줄보다 왼쪽은 그리퍼다 (`tower_grip.FACE_FROM_PX`)"""
SCORE, CLEAR = 0.8, 0.15
"""이만큼은 맞고, 둘째로 잘 맞는 자리(APART_MM 넘게 떨어진)보다 이만큼은 나아야 믿는다"""
APART_MM = 1.5
PASS_MM = 3.0
"""안쪽 블록이 바깥 블록보다 이만큼(과 처음의 틈) 넘게 더 나올 수는 없다. 12-27 실물의 마지막 장에서는 바깥 블록이 돌아 틈이 닫히며 1.8 mm 더 나왔다"""
PLAIN = 4.0
"""밝기가 이보다 고르면 무늬가 없는 면이다"""
UP = np.array([0.0, 0.0, 1.0])


class Seen(Protocol):
    """선 채 찍은 장 (`tower_grip.Frame`)."""

    @property
    def image(self) -> NDArray[np.uint8]: ...
    @property
    def K(self) -> F: ...
    @property
    def eye(self) -> F: ...


@dataclass(frozen=True)
class Off:
    """처음 자리에서 벗어난 양 [mm]."""

    out_mm: float
    """당기는 쪽으로"""
    up_mm: float
    score: float


@dataclass
class _Face:
    """블록 하나의 끝면: 가운데(처음 자리, 셀)와 가로 축."""

    center: F
    along: F
    notes: list[tuple[NDArray[np.uint8], tuple[int, int, int, int]]] = field(default_factory=list)
    """펴 둔 끝면(그림의 가운데가 늘 끝면의 가운데다)과 다 보이는 네모: 문 뒤의 첫 장과 마지막으로 읽힌 장"""


def flat(
    frame: Seen, origin: F, along: F, wide_mm: float, high_mm: float
) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """origin(셀)을 왼쪽 아래로, along과 위쪽으로 wide × high mm를 편 그림과 장에 있는 화소."""
    w, h = round(wide_mm * PX), round(high_mm * PX)
    x, y = np.meshgrid((np.arange(w) + 0.5) / PX, (np.arange(h) + 0.5) / PX)
    points = origin + (x[..., None] * along + y[..., None] * UP) * MM
    cam = (points - frame.eye[:3, 3]) @ frame.eye[:3, :3]
    uv = (cam @ frame.K.T).astype(np.float32)
    uv = uv[..., :2] / uv[..., 2:]
    rows, cols = frame.image.shape
    seen = (uv[..., 0] > FROM_PX) & (uv[..., 0] < cols - 4)
    seen &= (uv[..., 1] > 3) & (uv[..., 1] < rows - 4) & (cam[..., 2] > 0.02)
    out = cv2.remap(frame.image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
    return np.asarray(out, np.uint8), seen


def _span(seen: NDArray[np.bool_]) -> tuple[int, int]:
    """이어서 보이는 가장 넓은 데 [처음, 끝)."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], seen.astype(np.int8), [0]])))
    if not len(edge):
        return 0, 0
    a, b = max(zip(edge[::2], edge[1::2], strict=True), key=lambda s: s[1] - s[0])
    return int(a), int(b)


def _room(seen: NDArray[np.bool_]) -> tuple[int, int, int, int] | None:
    """다 보이는 가장 넓은 네모 (아래 줄, 위 줄, 왼쪽, 오른쪽): 장의 위나 아래 끝에 잘렸으면 그쪽을 줄인다."""
    high = seen.shape[0]
    ways = [(0, k) for k in range(high, 0, -3)] + [(k, high) for k in range(3, high, 3)]
    best = (0, (0, 0, 0, 0))
    for a, b in ways:
        c, d = _span(seen[a:b].all(axis=0))
        if d - c >= LEAST_MM[0] * PX and b - a >= LEAST_MM[1] * PX:
            best = max(best, ((b - a) * (d - c), (a, b, c, d)))
    return best[1] if best[0] else None


def _finer(v: F, k: int) -> float:
    """꼭대기의 화소 아래 자리."""
    if not 0 < k < len(v) - 1:
        return 0.0
    bend = float(v[k - 1] - 2 * v[k] + v[k + 1])
    return 0.5 * float(v[k - 1] - v[k + 1]) / bend if abs(bend) > 1e-9 else 0.0


def match(piece: NDArray[np.uint8], window: NDArray[np.uint8]) -> tuple[float, float, float, float]:
    """조각이 창에서 가장 잘 맞는 자리 (가로, 세로 [화소]), 맞은 정도, 둘째로 잘 맞는 자리와의 차."""
    m = np.asarray(cv2.matchTemplate(window, piece, cv2.TM_CCOEFF_NORMED), float)
    _, score, _, (x, y) = cv2.minMaxLoc(m)
    rest = m.copy()
    near = int(APART_MM * PX)
    rest[:, max(0, x - near) : x + near + 1] = -1.0
    return x + _finer(m[y], x), y + _finer(m[:, x], y), score, score - float(rest.max())


class Follow:
    """바로 위아래층 블록들의 끝면을 문 뒤의 첫 장부터 따라간다."""

    def __init__(self, blocks: Mapping[Key, F], layer: int, half: F, out: F) -> None:
        self.blocks = {k: T.copy() for k, T in blocks.items() if abs(k[0] - layer) == 1}
        self.half, self.out = half, out
        self.faces: dict[Key, _Face] = {}

    def start(self, frame: Seen) -> None:
        """이 장의 자리를 처음 자리로 둔다."""
        self.faces = {}
        for key, T in self.blocks.items():
            axis = T[:3, 0] * math.copysign(1.0, float(T[:3, 0] @ (frame.eye[:3, 3] - T[:3, 3])))
            center = T[:3, 3] + axis * self.half[0]
            along = T[:3, 1] * math.copysign(1.0, float(T[:3, 1] @ self.out))
            face = _Face(center, along)
            if self._keep(face, frame, Off(0.0, 0.0, 1.0)):
                self.faces[key] = face

    def _keep(self, face: _Face, frame: Seen, off: Off) -> bool:
        """그 자리(off)의 끝면을 펴서 둔다: 첫 장과 마지막 장만 남긴다. 좁게 보이거나 무늬가 없으면 두지 않는다."""
        a, b = HALF_MM
        at = face.center + (face.along * (off.out_mm - a) + UP * (off.up_mm - b)) * MM
        image, seen = flat(frame, at, face.along, 2 * a, 2 * b)
        room = _room(seen)
        if room is None or image[room[0] : room[1], room[2] : room[3]].std() < PLAIN:
            return False
        face.notes = [*face.notes[:1], (image, room)]
        return True

    def read(self, frame: Seen) -> dict[Key, Off]:
        """처음 자리에서 벗어난 양: 믿을 만하게 읽힌 블록만."""
        seen = {k: off for k, f in self.faces.items() if (off := self._read(f, frame)) is not None}
        found = self._in_order(seen)
        for key, off in found.items():
            self._keep(self.faces[key], frame, off)
        return found

    def _in_order(self, seen: Mapping[Key, Off]) -> dict[Key, Off]:
        """층마다 바깥 블록부터 보며, 바깥 블록을 지나간 것으로 읽힌 안쪽 블록은 버린다: 그 자리에 보이는 바깥 블록을 맞춘 것이다."""
        found: dict[Key, Off] = {}
        far = {k: float(self.faces[k].center @ self.out) / MM for k in seen}
        for layer in {k[0] for k in seen}:
            outer: Key | None = None
            for key in sorted((k for k in seen if k[0] == layer), key=lambda k: -far[k]):
                if outer is not None:
                    gap = max(far[outer] - far[key] - 2 * self.half[1] / MM, 0.0)
                    if seen[key].out_mm > seen[outer].out_mm + gap + PASS_MM:
                        continue
                outer, found[key] = key, seen[key]
        return found

    def _read(self, face: _Face, frame: Seen) -> Off | None:
        a, b = HALF_MM
        at = face.center - (face.along * (a + IN_MM) + UP * (b + UP_MM)) * MM
        window, seen = flat(frame, at, face.along, 2 * a + IN_MM + FAR_MM, 2 * (b + UP_MM))
        room = _room(seen)
        if room is None:
            return None
        w0, w1, w2, w3 = room
        window = window[w0:w1, w2:w3]
        lift, spare = round(UP_MM * PX), round(SPARE_MM * PX)
        best: Off | None = None
        for image, (r0, r1, c0, c1) in face.notes:
            low, top = max(r0, w0 - lift + spare), min(r1, w1 - lift - spare)
            if top - low < LEAST_MM[1] * PX:
                continue
            for size in PIECE_MM:
                n = min(round(size * PX), c1 - c0, w3 - w2 - 2)
                if n < LEAST_MM[0] * PX:
                    continue
                for start in {c0, (c0 + c1 - n) // 2, c1 - n}:
                    x, y, score, clear = match(image[low:top, start : start + n], window)
                    out = (x + w2 - start) / PX - IN_MM
                    if score < SCORE or clear < CLEAR or out > FAR_MM:
                        continue
                    if best is None or score > best.score:
                        best = Off(out, (y + w0 - low) / PX - UP_MM, score)
        return best
