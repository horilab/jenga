"""먼 보기 (0006의 1, 2): 버티기 하나의 장에서 블록마다 자세와 믿음을 낸다.

1. 깊이를 겹친다 (화소마다 가운데 값).
2. 볼 곳(셀 좌표 상자) 안에서 책상 위로 솟은 화소로 윤곽을 찾고 여유를 두어 자른다. 정답 그리기의 자름과 같아,
   모델이 배운 크기로 본다. 깊이 점이 볼 곳 밖인 조각과 가운데가 볼 곳 밖인 블록은 버린다 (뒤의 물건, 0006의 11).
3. 분할 모델이 장마다 면 조각을 낸다. 장 사이에 같은 부류로 IoU 0.5 넘게 겹치는 조각을 묶어, 반 넘는 장에 나온
   묶음만 쓴다 (화소도 반 넘게 칠해진 곳만): "답은 장마다 낸 값의 가운데 값"(0006의 2의 1)을 조각에서 지킨다.
4. 조각마다 깊이 점에 평면을 맞추고 블록 크기의 상자를 맞춘다 (horilab_vision.boxes). 블록은 보통 눕혀 있어 두께
   축을 위로 본다. 블록 꼴이 아닌 상자(크기 차나 면 rms가 너무 큰 것, `NOT_A_BLOCK`)는 내지 않는다.
5. 끝면이 보이는 블록은 줄로도 읽어(stripes) 두 읽기가 같은 끝면을 내는지 본다 (0006의 2의 5, 홈 사이보다 좁은
   params의 same_end 안): 같으면 믿음을 그대로 두고, 줄을 못 읽으면 NO_LINE배, 다르면 DIFFER배에 경고를 낸다.
6. 믿음 = 모델 점수 × 나온 장의 몫 × 평면이 고른 정도 × 크기가 맞는 정도 × 5의 몫.
7. 볼 곳 둘레의 책상 높이를 잰다 (0006의 5).
8. 잘 보였나 (`jenga_perception.quality`, 2026-12-11): 모델이 블록 면으로 본 화소(3의 묶음)에서 깊이가 읽힌 몫,
   하얗게 날아간 몫, 잰 거리. 조각이 없으면 화소 0이다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from horilab_msgs import Pose
from horilab_vision.boxes import BoxFit, FaceSeen, fit_boxes
from horilab_vision.depth import fit_plane, in_box, median_depth, moved, points_of
from horilab_vision.models import Piece
from jenga_msgs import Axis, Block, Face, Seen, SeenWarning
from jenga_perception.hold import Hold
from jenga_perception.quality import measure
from jenga_perception.stripes import EndRead, read_end
from jenga_tower.geometry import TowerGeometry
from jenga_tower.params import JengaParams

CLASSES: tuple[Face, ...] = ("end", "side", "top")  # 모델 부류의 차례가 블록 축의 차례다
AXES: tuple[Axis, ...] = ("x", "y", "z")
Z = np.array([0.0, 0.0, 1.0])
FLOOR = 0.006  # 책상 위로 이만큼 솟아야 블록으로 본다 (정답 그리기와 같다)
MIN_OUTLINE = 2000  # 윤곽이 이 화소보다 작으면 볼 것이 없다 (정답 그리기와 같다)
MIN_POINTS = 30  # 평면을 맞출 깊이 점의 최소 수
RMS_SCALE = 0.001  # 평면 rms가 이만큼이면 믿음 e^-1배
SIZE_SCALE = 0.004  # 보인 길이와 블록 크기의 차가 이만큼이면 믿음 e^-1배
NOT_A_BLOCK = 3.0
"""크기 차가 SIZE_SCALE의, 면 rms가 RMS_SCALE의 이만큼 배를 넘는 상자는 블록 꼴이 아니라 블록으로 내지 않는다 (12 mm,
3 mm: 그 항 하나만으로 믿음 e^-9배 아래). 2026-12-12 실물 판 1: 장면 없이 넓힌 볼 곳(값 파일 탑 자리 ±80 mm)으로 맨 위층을
내려다본 장에서 모델이 하얀 위팔을 블록 면으로 보았고, 상자가 맞지 않았는데(믿음 1e-13) 블록으로 냈다. 게임이 그것을 탑
위 블록으로 장면에 넣어, 팔이 선 자리가 막혀 어디로도 못 갔다. 그 판의 진짜 블록 25개는 가장 낮은 믿음이 0.057이라 항마다
크기 차 6.8 mm, rms 1.7 mm 아래여서 다 남는다"""
NO_LINE, DIFFER = 0.8, 0.5
TABLE_BAND = 0.03  # 책상 높이를 재는 띠: 볼 곳 둘레 이만큼
PAD = 0.01  # 볼 곳의 옆 여유: 블록 가운데와 면의 점이 이 밖이면 버린다
IOU = 0.5

Segment = Callable[[np.ndarray], list[Piece]]
"""자른 사진(BGR) 한 장 → 조각 (자른 칸 화소의 마스크)."""
Agreement = Literal["agree", "differ", "unread", "no_end"]


@dataclass(frozen=True)
class Region:
    """볼 곳: 셀 좌표 상자 [m]."""

    lo: np.ndarray
    hi: np.ndarray


def tower_region(geom: TowerGeometry, params: JengaParams) -> Region:
    """탑 자리: 탑 가운데에서 블록 반길이 + 미는 깊이 + 10 mm, 높이는 처음 탑보다 세 층 위까지 (탑 위 블록)."""
    reach = params.block.length / 2 + params.push.depth + 0.010
    top = params.block.thickness * (geom.layers + 3)
    c = geom.center
    return Region(
        np.array([c[0] - reach, c[1] - reach, FLOOR]), np.array([c[0] + reach, c[1] + reach, top])
    )


def pick_region(params: JengaParams) -> Region:
    """집는 자리: 블록 두 겹 높이까지."""
    x, y = params.pick.x, params.pick.y
    return Region(
        np.array([x[0], y[0], FLOOR]), np.array([x[1], y[1], 2 * params.block.thickness + 0.01])
    )


@dataclass(frozen=True)
class Voted:
    """장 사이에 묶은 조각."""

    cls: int
    score: float  # 묶음 점수의 가운데 값
    seen: float  # 나온 장의 몫
    mask: np.ndarray  # 자른 칸 크기의 bool


@dataclass(frozen=True)
class FarSeen:
    seen: Seen
    fits: list[BoxFit]  # seen.blocks와 같은 차례
    reads: list[EndRead | None]  # 블록마다 줄 읽기 (끝면이 없거나 못 읽었으면 None)
    agreement: list[Agreement]
    voted: list[Voted]
    crop: tuple[int, int, int, int] | None


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _iou(a: Piece, b: Piece, boxes: dict[int, tuple[int, int, int, int] | None]) -> float:
    ba, bb = boxes[id(a)], boxes[id(b)]
    if ba is None or bb is None:
        return 0.0
    x0, y0 = min(ba[0], bb[0]), min(ba[1], bb[1])
    x1, y1 = max(ba[2], bb[2]), max(ba[3], bb[3])
    if min(ba[2], bb[2]) <= max(ba[0], bb[0]) or min(ba[3], bb[3]) <= max(ba[1], bb[1]):
        return 0.0
    ma, mb = a.mask[y0:y1, x0:x1], b.mask[y0:y1, x0:x1]
    union = int((ma | mb).sum())
    return int((ma & mb).sum()) / union if union else 0.0


def vote(per_frame: Sequence[Sequence[Piece]]) -> list[Voted]:
    """장마다의 조각을 묶어 반 넘는 장에 나온 것만 남긴다."""
    frames = len(per_frame)
    boxes = {id(p): _bounds(p.mask) for pieces in per_frame for p in pieces}
    groups: list[list[Piece]] = []
    owners: list[set[int]] = []
    for f, pieces in enumerate(per_frame):
        for piece in sorted(pieces, key=lambda p: -p.score):
            best, best_iou = -1, IOU
            for g, group in enumerate(groups):
                if f in owners[g] or group[0].cls != piece.cls:
                    continue
                overlap = _iou(group[0], piece, boxes)
                if overlap > best_iou:
                    best, best_iou = g, overlap
            if best < 0:
                groups.append([piece])
                owners.append({f})
            else:
                groups[best].append(piece)
                owners[best].add(f)
    out = []
    for group in groups:
        if len(group) * 2 <= frames:
            continue
        count = np.sum([p.mask for p in group], axis=0)
        out.append(
            Voted(
                cls=group[0].cls,
                score=float(np.median([p.score for p in group])),
                seen=len(group) / frames,
                mask=count * 2 > len(group),
            )
        )
    return out


def outline_crop(
    depth: np.ndarray, K: np.ndarray, T_cam: np.ndarray, region: Region, margin: int
) -> tuple[int, int, int, int] | None:
    """볼 곳(±10 mm) 안에서 책상 위로 솟은 화소의 둘레 칸에 margin을 더한 칸. 너무 작으면 None이다."""
    pad = np.array([0.01, 0.01, 0.0])
    inside = in_box(depth, K, T_cam, region.lo - pad, region.hi + pad)
    found = _bounds(inside)
    if found is None or inside.sum() < MIN_OUTLINE:
        return None
    h, w = depth.shape
    x0, y0, x1, y1 = found
    return max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, w), min(y1 + margin, h)


def table_height(
    depth: np.ndarray, K: np.ndarray, T_cam: np.ndarray, region: Region
) -> float | None:
    """볼 곳 둘레 띠(TABLE_BAND)에서 책상(셀 z 0 둘레 ±10 mm)의 높이 [m]. 점이 모자라면 None이다."""
    lo = np.array([region.lo[0], region.lo[1], -0.01])
    hi = np.array([region.hi[0], region.hi[1], 0.01])
    band = np.array([TABLE_BAND, TABLE_BAND, 0.0])
    ring = in_box(depth, K, T_cam, lo - band, hi + band) & ~in_box(depth, K, T_cam, lo, hi)
    z = moved(points_of(depth, K, ring), T_cam)[:, 2]
    if len(z) < 200:
        return None
    z = z[np.abs(z - np.median(z)) < 0.002]  # 책상 위의 작은 것은 뺀다
    return float(np.median(z)) if len(z) >= 100 else None


def inside(points: np.ndarray, region: Region, pad: float = PAD) -> np.ndarray:
    """볼 곳(옆으로 pad 더, 책상 바로 위부터) 안의 점."""
    lo = np.array([region.lo[0] - pad, region.lo[1] - pad, -0.005])
    hi = np.array([region.hi[0] + pad, region.hi[1] + pad, region.hi[2]])
    return np.all(points >= lo, axis=1) & np.all(points <= hi, axis=1)


def faces_of(
    voted: Sequence[Voted],
    depth: np.ndarray,
    K: np.ndarray,
    T_cam: np.ndarray,
    crop: tuple[int, int, int, int],
    region: Region,
) -> list[FaceSeen]:
    """조각마다 깊이 점(셀 좌표)에 평면을 맞춘다. 점이 반 넘게 볼 곳 밖인 조각(뒤의 물건)은 버린다 (0006의 11)."""
    x0, y0, x1, y1 = crop
    shifted = K.copy()
    shifted[0, 2] -= x0
    shifted[1, 2] -= y0
    window = depth[y0:y1, x0:x1]
    camera = T_cam[:3, 3]
    faces = []
    for v in voted:
        points = moved(points_of(window, shifted, v.mask), T_cam)
        within = inside(points, region)
        if within.sum() * 2 <= len(points):
            continue
        points = points[within]
        plane = fit_plane(points, toward=camera, min_points=MIN_POINTS)
        if plane is None:
            continue
        faces.append(
            FaceSeen(axis=v.cls, plane=plane, points=points[plane.inliers], score=v.score * v.seen)
        )
    return faces


def upright(T: np.ndarray) -> np.ndarray:
    """두께 축이 아래를 보면 길이 축 둘레로 180° 돌린다 (블록은 그래도 같은 모양이다). 탑 계산은 z가 위인 블록을 본다."""
    if float(T[:3, 2] @ Z) >= 0:
        return T
    flipped = T.copy()
    flipped[:3, 1], flipped[:3, 2] = -T[:3, 1], -T[:3, 2]
    return flipped


def end_reading(
    fit: BoxFit, hold: Hold, params: JengaParams, size: np.ndarray
) -> tuple[EndRead | None, Agreement]:
    """끝면을 장마다 줄로 읽어 가운데 값을 낸다. 반 넘는 장에서 읽어야 읽은 것으로 본다."""
    ends = [f for f in fit.faces if f.axis == 0]
    if not ends:
        return None, "no_end"
    R, center = fit.T[:3, :3], fit.T[:3, 3]
    outward = R[:, 0] * math.copysign(1.0, float(ends[0].plane.normal @ R[:, 0]))
    inv = np.linalg.inv(hold.T_cam)
    c0 = inv[:3, :3] @ (center + outward * size[0] / 2) + inv[:3, 3]
    eu, ev = inv[:3, :3] @ R[:, 1], inv[:3, :3] @ R[:, 2]
    reads = [read_end(image[:, :, 0], hold.K, c0, eu, ev, params.marks) for image in hold.images]
    found = [r for r in reads if r is not None]
    if len(found) * 2 <= len(reads):
        return None, "unread"
    read = EndRead(
        lateral=float(np.median([r.lateral for r in found])),
        height=float(np.median([r.height for r in found])),
        length=float(np.median([r.length for r in found])),
        score=float(np.mean([r.score for r in found])),
        mirror=sum(r.mirror for r in found) * 2 > len(found),
        contrast=float(np.median([r.contrast for r in found])),
    )
    gap = math.hypot(read.lateral, read.height)
    return read, "agree" if gap <= params.look.same_end else "differ"


def block_shaped(fit: BoxFit) -> bool:
    """맞춘 상자가 블록 꼴이다: 보인 길이와 블록 크기의 차, 면 평면의 rms가 블록이라 볼 수 있는 안이다 (`NOT_A_BLOCK`)."""
    return fit.size_error <= NOT_A_BLOCK * SIZE_SCALE and fit.rms <= NOT_A_BLOCK * RMS_SCALE


def confidence(fit: BoxFit, agreement: Agreement) -> float:
    score = max(f.score for f in fit.faces)
    flat = math.exp(-((fit.rms / RMS_SCALE) ** 2))
    size_ok = math.exp(-((fit.size_error / SIZE_SCALE) ** 2))
    share = {"agree": 1.0, "no_end": 1.0, "unread": NO_LINE, "differ": DIFFER}[agreement]
    return float(np.clip(score * flat * size_ok * share, 0.0, 1.0))


def see_far(
    hold: Hold,
    segment: Segment,
    params: JengaParams,
    region: Region,
    *,
    model: str | None = None,
) -> FarSeen:
    """버티기 하나에서 볼 곳의 블록을 본다."""
    depth = median_depth(hold.depths)
    table = table_height(depth, hold.K, hold.T_cam, region)
    warnings: list[SeenWarning] = []
    if table is not None and abs(table) > params.look.table_warn:
        warnings.append("table_height")
    crop = outline_crop(depth, hold.K, hold.T_cam, region, params.look.crop_margin_px)
    fits: list[BoxFit] = []
    reads: list[EndRead | None] = []
    agreement: list[Agreement] = []
    blocks: list[Block] = []
    voted: list[Voted] = []
    if crop is not None:
        x0, y0, x1, y1 = crop
        per_frame = [
            [p for p in segment(image[y0:y1, x0:x1]) if p.score >= params.look.min_score]
            for image in hold.images
        ]
        voted = vote(per_frame)
        size = np.array([params.block.length, params.block.width, params.block.thickness])
        faces = faces_of(voted, depth, hold.K, hold.T_cam, crop, region)
        for fit in fit_boxes(faces, size, up=Z, up_axis=2):
            if not inside(fit.T[None, :3, 3], region)[0] or not block_shaped(fit):
                continue
            read, agree = end_reading(fit, hold, params, size)
            if agree == "differ" and "readings_differ" not in warnings:
                warnings.append("readings_differ")
            seen_faces: list[Face] = [
                name for k, name in enumerate(CLASSES) if any(f.axis == k for f in fit.faces)
            ]
            blocks.append(
                Block(
                    pose=Pose.from_matrix(upright(fit.T)),
                    confidence=confidence(fit, agree),
                    faces=seen_faces,
                    measured=[AXES[k] for k in range(3) if fit.measured[k]],
                )
            )
            fits.append(fit)
            reads.append(read)
            agreement.append(agree)
    pieces = np.zeros(depth.shape, bool)
    if crop is not None:
        x0, y0, x1, y1 = crop
        for v in voted:
            pieces[y0:y1, x0:x1] |= v.mask
    middle = hold.images[len(hold.images) // 2]
    seen = Seen(
        t_ms=hold.t_ms,
        blocks=blocks,
        camera=Pose.from_matrix(hold.T_cam),
        table_z_mm=None if table is None else table * 1e3,
        warnings=warnings,
        model=model,
        frames=list(hold.frames),
        quality=measure(middle[:, :, 0] if middle.ndim == 3 else middle, depth, pieces),
    )
    return FarSeen(seen=seen, fits=fits, reads=reads, agreement=agreement, voted=voted, crop=crop)
