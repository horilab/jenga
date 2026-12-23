"""지금 장에 로봇이 믿는 것을 겹쳐 그린다 (갈래 007, 2026-12-23): 곁(Claude)이 사진 한 장으로 어디가 얼마나 어긋났는지 보게 한다.

- 노랑: 믿는 자리의 블록이 카메라를 보는 면. 지금 건드리는 블록은 굵고, 앞 블록에 가렸으면 모서리를 다 그린다 (옆에서 물 때).
- 초록: 가까이서 잰 만큼 옮긴 자리. 사진 속 블록에 겹치면 바로 잰 것이다. 노랑과 겹치면 (벗어남 0) 초록만 보인다.
- 빨강: 가까이서 잰 도구 끝(십자. 못 읽었으면 팔 셈의 끝)과 도구 축의 앞뒤 20 mm. 동그라미는 도구가 지금 겨눈 대로 곧게 나아가 닿을 자리다: 밀 때는 이것이 진짜 끝면
  가운데에 있나를 본다. 십자는 끝면 앞에 떠 있어, 비스듬히 보는 장에서는 닿을 자리와 어긋나 보인다.
- 가위표: 가린 블록을 옆에서 물 때 손가락이 오므려질 데. 초록은 초록 자리를 물 때, 노랑은 셈한 자리를 물 때다.
- 하늘색 자: 건드리는 블록의 면 가운데(가렸으면 초록 가위표)에서 side+(미는 쪽을 보고 왼쪽)와 up+로 20 mm, 가운데 점이 10 mm다. 카메라가
  뒤집혀 있으면 자도 뒤집혀 있다: 값은 자를 보고 적는다.
- 오른쪽은 그 자의 둘레 SPAN_MM 넓이를 키운 것이다.

사람이 둔 수를 읽은 것은 따로 그린다 (`turned`): 본 장마다 탑 둘레를 잘라 나란히 놓고, 끝면마다 층과 자리("8+1")를 적는다. 뺐다고 읽은 자리는 빨강,
위의 새 블록은 초록이다.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
Slot = tuple[int, int]

Color = tuple[int, int, int]
YELLOW, GREEN, RED, BLUE = (0, 220, 255), (0, 230, 0), (0, 0, 255), (255, 190, 0)
NEAR_LAYERS = 3
"""건드리는 층에서 이만큼 안의 블록만 그린다"""
RULER_MM = (10.0, 20.0)
UP = np.array([0.0, 0.0, 1.0])
FAR_PX = 2e4
HIT_PX = 7
"""닿을 자리에 그리는 동그라미의 반지름"""
SPAN_MM, PANEL_W, ZOOM = 60.0, 540, (1.0, 4.0)
"""가까이 볼 넓이 [mm], 그것을 키운 그림의 폭 [px] (높이는 장과 같다), 배수의 한계"""
FACING = 0.2
"""끝면을 이보다 비스듬히 보면 (보는 쪽과 면이 보는 쪽의 cos) 자리를 적지 않는다"""
TURN_H, AROUND_PX = 900, 40
"""사람이 둔 수를 그린 그림의 높이 [px]와, 그린 것 둘레에 남기는 폭 [px]"""
Box = tuple[int, int, int, int]
"""장에서 볼 네모: 왼쪽, 위, 오른쪽, 아래 [px]"""


def pixels(points: F, K: F, T_cam: F) -> F | None:
    """점들(n×3, 셀 [m])이 오는 화소. 카메라 바로 앞이나 뒤의 점이 있으면 없다."""
    T = np.linalg.inv(T_cam)
    cam = points @ T[:3, :3].T + T[:3, 3]
    if cam[:, 2].min() < 0.03:
        return None
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    return uv if np.abs(uv).max() < FAR_PX else None


def side(T: F, half_m: F, axis: int, s: float) -> tuple[F, F]:
    """블록의 한 면(블록의 축 axis의 s쪽): 가운데와 네 모서리."""
    c = T[:3, 3] + T[:3, axis] * s * half_m[axis]
    a, b = (axis + 1) % 3, (axis + 2) % 3
    ea, eb = T[:3, a] * half_m[a], T[:3, b] * half_m[b]
    return c, np.array([c + ea + eb, c + ea - eb, c - ea - eb, c - ea + eb])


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
    return *side(T, half_m, axis, s), axis


def front(T: F, half_m: F, K: F, T_cam: F) -> F | None:
    """블록이 카메라를 마주 보는 면의 네 모서리 화소."""
    return pixels(face_of(T, half_m, T_cam[:3, 3])[1], K, T_cam)


def shifted(T: F, off_m: F) -> F:
    out = T.copy()
    out[:3, 3] += off_m
    return out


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


def touched(T: F, half_m: F, T_cam: F, tip: F | None, hidden: bool) -> F:
    """건드릴 데 [m]: 블록의 면 가운데. 앞 블록에 가렸으면 (hidden) 도구가 제 축을 따라 블록 가운데 깊이까지 나아간 데이고, 거기서 손가락을
    오므린다."""
    if tip is None or not hidden:
        return face_of(T, half_m, T_cam[:3, 3])[0]
    z = tip[:3, 2]
    return tip[:3, 3] + z * float((T[:3, 3] - tip[:3, 3]) @ z)


def spot(
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    key: Slot | None,
    off_m: F,
    tip: F | None,
) -> tuple[F, float] | None:
    """가까이 볼 화소(`touched`)와 키울 배수: 그 거리에서 SPAN_MM 넓이가 들게 키운다."""
    if key is None or key not in blocks:
        return None
    hidden = key not in shown(blocks, half_m, T_cam, key)
    c = touched(blocks[key], half_m, T_cam, tip, hidden) + off_m
    at = pixels(c[None], K, T_cam)
    if at is None:
        return None
    far = float((c - T_cam[:3, 3]) @ T_cam[:3, 2])
    return at[0], float(np.clip(PANEL_W * far / (SPAN_MM * 1e-3 * K[0, 0]), *ZOOM))


def corner(image: NDArray[np.uint8], at: F, zoom: float) -> tuple[float, float]:
    """화소 at 둘레의 네모(폭 PANEL_W / zoom, 높이는 장의 zoom분의 1)의 왼쪽 위."""
    h, w = image.shape[:2]
    left = float(np.clip(at[0] - PANEL_W / zoom / 2, 0.0, w - PANEL_W / zoom))
    top = float(np.clip(at[1] - h / zoom / 2, 0.0, h - h / zoom))
    return left, top


def around(image: NDArray[np.uint8], at: F, zoom: float) -> NDArray[np.uint8]:
    """화소 at 둘레만 잘라 낸 장."""
    left, top = (int(v) for v in corner(image, at, zoom))
    return image[top : top + int(image.shape[0] / zoom), left : left + int(PANEL_W / zoom)]


def closer(image: NDArray[np.uint8], K: F, at: F, zoom: float) -> tuple[NDArray[np.uint8], F]:
    """화소 at 둘레를 키운 장과, 그 장의 K."""
    (left, top), h = corner(image, at, zoom), image.shape[0]
    A = np.array([[zoom, 0.0, -zoom * left], [0.0, zoom, -zoom * top], [0.0, 0.0, 1.0]])
    big = cv2.warpAffine(image, A[:2], (PANEL_W, h), flags=cv2.INTER_CUBIC)
    return big.astype(np.uint8), A @ K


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
    hit: F | None = None,
) -> NDArray[np.uint8]:
    """장 전체와, 건드리는 블록이 있으면 그 둘레를 키운 것을 나란히 (`paint`)."""
    out = paint(image, K, T_cam, blocks, half_m, key, off_m, tip, text, hit)
    near = spot(K, T_cam, blocks, half_m, key, off_m, tip)
    if near is None:
        return out
    big, K_near = closer(image, K, *near)
    return np.hstack([out, paint(big, K_near, T_cam, blocks, half_m, key, off_m, tip, hit=hit)])


def paint(
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    key: Slot | None,
    off_m: F,
    tip: F | None,
    text: str = "",
    hit: F | None = None,
) -> NDArray[np.uint8]:
    """image: 찍은 장, T_cam: 카메라 → 셀 (팔 셈), blocks: 믿는 블록 자세, key: 건드리는 블록, off_m: 탑이 벗어나 보이는 양, tip:
    도구 끝 (z가 도구 축), hit: 도구가 곧게 나아가 닿을 자리."""
    out = lit(image)

    def polygon(points: F | None, color: Color, thick: int) -> None:
        outline(out, points, color, thick)

    seen = shown(blocks, half_m, T_cam, key)
    for k in seen:
        thick = 2 if k == key else 1
        polygon(front(blocks[k], half_m, K, T_cam), YELLOW, thick)
        polygon(front(shifted(blocks[k], off_m), half_m, K, T_cam), GREEN, thick)
    if key is not None and key in blocks and key not in seen:
        for T, color in ((blocks[key], YELLOW), (shifted(blocks[key], off_m), GREEN)):
            for axis in range(3):
                for s in (1.0, -1.0):
                    polygon(pixels(side(T, half_m, axis, s)[1], K, T_cam), color, 1)
    if key is not None and key in blocks:
        c = touched(blocks[key], half_m, T_cam, tip, key not in seen)
        marks = None if tip is None else pixels(np.array([c, c + off_m]), K, T_cam)
        if marks is not None and key not in seen:
            for at, color in zip(marks, (YELLOW, GREEN), strict=True):
                where = tuple(int(v) for v in np.rint(at))
                cv2.drawMarker(out, where, color, cv2.MARKER_TILTED_CROSS, 14, 2)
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
    touch = None if hit is None else pixels(hit[None], K, T_cam)
    if touch is not None:
        u, v = (int(x) for x in np.rint(touch[0]))
        cv2.circle(out, (u, v), HIT_PX, RED, 2, cv2.LINE_AA)
    if text:
        write(out, text, (8, 24))
    return out


def lit(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """그림을 그릴 장: 어두운 장은 밝힌다."""
    flat = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    low, high = (float(v) for v in np.percentile(flat, (1.0, 99.0)))
    gain = 255.0 / (high - low) if 5.0 < high - low < 120.0 else 1.0
    shift = -low * gain if gain != 1.0 else 0.0
    return np.clip(flat.astype(np.float32) * gain + shift, 0, 255).astype(np.uint8)


def outline(out: NDArray[np.uint8], points: F | None, color: Color, thick: int) -> None:
    if points is not None:
        at = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [at], True, color, thick, cv2.LINE_AA)


def write(
    out: NDArray[np.uint8],
    text: str,
    at: tuple[int, int],
    size: float = 0.6,
    color: Color = (255, 255, 255),
) -> None:
    """검은 테두리를 두른 글 (at: 왼쪽 아래)."""
    cv2.putText(out, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4)
    cv2.putText(out, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1)


# ---- 사람이 둔 수 ----


def turned(
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    gone: Collection[Slot],
    tops: Iterable[F],
    new: Iterable[F],
) -> tuple[NDArray[np.uint8], Box]:
    """사람이 둔 수를 읽은 것을 겹친 장과, 그 장에서 볼 네모. blocks: 사람이 두기 전에 믿던 블록, gone: 뺐다고 읽은 자리, tops: 위에 있다고 믿는
    블록, new: 그 가운데 새로 읽은 것."""
    out, eye, drawn = lit(image), T_cam[:3, 3], []

    def toward(T: F, axis: int, s: float) -> float:
        c = side(T, half_m, axis, s)[0]
        return float((eye - c) @ T[:3, axis]) * s / float(np.linalg.norm(eye - c))

    def face(T: F, axis: int, s: float, color: Color, thick: int) -> F | None:
        at = pixels(side(T, half_m, axis, s)[1], K, T_cam)
        outline(out, at, color, thick)
        if at is not None:
            drawn.append(at)
        return at

    def body(T: F, color: Color, thick: int) -> None:
        for axis in range(3):
            for s in (1.0, -1.0):
                if toward(T, axis, s) > 0.0:
                    face(T, axis, s, color, thick)

    ends = {k: max((1.0, -1.0), key=lambda s, T=T: toward(T, 0, s)) for k, T in blocks.items()}
    ends = {k: s for k, s in ends.items() if toward(blocks[k], 0, s) > FACING}
    for k, s in sorted(ends.items(), key=lambda e: e[0] in gone):  # 뺀 자리를 맨 위에 그린다
        color, thick = (RED, 2) if k in gone else (YELLOW, 1)
        at = face(blocks[k], 0, s, color, thick)
        if at is not None:
            (left, upper), (right, lower) = at.min(axis=0), at.max(axis=0)
            size = float(np.clip((right - left) / 80.0, 0.3, 0.6))
            where = (int((left + right) / 2 - 26 * size), int((upper + lower) / 2 + 9 * size))
            write(out, f"{k[0]}{k[1]:+d}", where, size, color)
    for T in tops:
        body(T, YELLOW, 1)
    for T in new:
        body(T, GREEN, 2)
    h, w = out.shape[:2]
    if not drawn:
        return out, (0, 0, w, h)
    every = np.vstack(drawn)
    left, upper = np.clip(every.min(axis=0) - AROUND_PX, 0.0, (w - 2, h - 2)).astype(int)
    right, lower = np.clip(every.max(axis=0) + AROUND_PX, (left + 2, upper + 2), (w, h)).astype(int)
    return out, (int(left), int(upper), int(right), int(lower))


def beside(
    pictures: Sequence[tuple[NDArray[np.uint8], Box]], names: Sequence[str] = ()
) -> NDArray[np.uint8]:
    """장마다 볼 네모만 잘라 높이를 맞춰 나란히 놓은 그림."""
    parts = []
    for i, (image, (left, upper, right, lower)) in enumerate(pictures):
        part = image[upper:lower, left:right]
        wide = max(1, round((right - left) * TURN_H / (lower - upper)))
        part = cv2.resize(part, (wide, TURN_H), interpolation=cv2.INTER_AREA).astype(np.uint8)
        if i < len(names):
            write(part, names[i], (8, 24))
        parts.append(part)
    return np.hstack(parts)


def save(file: Path, image: NDArray[np.uint8]) -> None:
    """한글이 든 자리에도 쓴다 (cv2.imwrite는 윈도에서 못 쓰고도 말하지 않는다)."""
    done, data = cv2.imencode(file.suffix, image)
    if not done:
        raise RuntimeError(f"그림을 못 만들었다: {file.name}")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data.tobytes())
