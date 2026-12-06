"""탑 밖에 놓인 블록의 정답 그리기 셈 (jenga 0006의 6): 버티기 한 장의 깊이에서 책상에 놓인 블록 상자를 맞추고 면을 그린다.

- 카메라 좌표에서 맞춘다. 팔이 아는 카메라 자세는 책상 평면을 어림할 때와 일할 곳(집는 자리, 탑 자리)을 가를 때만
  쓴다. 그래서 보기 자세마다 5 ~ 12 mm 틀리는 카메라 자세(R1 판 1 사진 찍기, 2026-12-06)가 정답에 들지 않는다.
- 책상: 팔이 아는 책상 ±40 mm 안의 점에서 평면을 셋까지 찾아, 팔이 아는 높이 ±25 mm·법선 5° 안에서 지지가 넉넉한 것
  가운데 가장 낮은 것 (블록 윗면이 18 ~ 25 mm 위에 평면을 하나 더 만든다).
- 블록: 높이 띠(옆으로 선 블록 윗면 25 mm, 누운 블록 윗면 18.17 mm)마다 책상 평면의 1 mm 칸에 찬 칸을 찍는다. 광선이
  그 높이를 지나 책상에 닿은 칸은 빈 칸, 사진 밖·깊이 없음·더 가까운 것에 가린 칸은 모름이다. 크기를 아는 사각형을
  2 mm 칸에서 찾고 1 mm 칸에서 다듬어 하나씩 받는다. 점수 = 찬 칸 - 2·덜 찬 칸 - 3·빈 칸 - 2·둘레 띠(1.5 ~ 4 mm)의 찬 칸.
  둘레 띠가 두 블록에 걸친 사각형을 밀어낸다.
- 설명 못 한 곳: 블록 윗면 높이로 솟았는데 받은 상자가 덮지 않은 곳(서로 붙은 블록, 사진 가장자리에서 잘린 블록)은
  사진에서 책상 밝기로 덮고 정답에서도 뺀다. 정답 없는 블록이 장에 남지 않게 한다.
- 위를 보는 면의 깊이가 4 mm 안에서 맞는 몫이 0.6보다 작은 상자가 있으면 그 장은 쓰지 않는다 (fit 0).
모든 길이는 m다.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from jenga_learn.render import Block, Camera, Drawn, label_lines, render

# 일할 곳 (셀 x, y 범위, m): 집는 자리(블록을 쏟는 곳)와 탑 자리. 팔이 아는 카메라 자세로 넉넉히 가른다
AREAS = (((0.030, 0.330), (-0.320, -0.020)), ((0.100, 0.240), (0.110, 0.250)))
CELL = 0.001
MIN_AGREE = 0.6  # 위를 보는 면의 화소 가운데 깊이가 4 mm 안에서 맞는 몫
MIN_HOLE_PX = 300  # 설명 못 한 덩어리로 칠 크기 (화소)


@dataclass(frozen=True)
class View:
    ir: np.ndarray  # (h, w) uint8 왼쪽 눈 영상
    depth: np.ndarray  # (h, w) m, 0은 없음 (버티기 장들의 가운데 값)
    K: np.ndarray  # (3, 3) 깊이와 왼쪽 눈 영상이 같은 렌즈
    T_arm: np.ndarray  # (4, 4) 팔이 아는 카메라 → 셀 (어림)


@dataclass(frozen=True)
class Band:
    name: str
    lo: float
    hi: float
    top: float  # 윗면 높이
    size: tuple[float, float]  # 윗면 (길이, 폭)


def bands(block: tuple[float, float, float]) -> tuple[Band, ...]:
    """옆으로 선 블록(윗면 길이 × 두께, 높이 폭)을 먼저, 누운 블록(윗면 길이 × 폭, 높이 두께)을 다음에 찾는다."""
    length, width, thick = block
    return (
        Band("side-up", width - 0.0025, width + 0.004, width, (length, thick)),
        Band("flat", thick - 0.0047, thick + 0.0033, thick, (length, width)),
    )


@dataclass(frozen=True)
class Plane:
    n: np.ndarray  # 카메라 쪽(위)을 보는 단위 법선, 카메라 좌표
    d: float  # n·p + d = 0. d는 카메라의 책상 위 높이
    inliers: int = 0


@dataclass(frozen=True)
class Fit:
    band: str
    center: np.ndarray  # 블록 가운데, 카메라 좌표
    R: np.ndarray  # 블록 축(x 길이, y 폭, z 두께) → 카메라
    fill: float  # 사각형 안의 본 칸 가운데 찬 칸 몫
    seen: float  # 사각형 안의 본 칸 몫


@dataclass
class ViewFit:
    plane: Plane
    fits: list[Fit] = field(default_factory=list)
    height: np.ndarray | None = None  # 화소마다 책상 위 높이 (m, 깊이 없는 곳 nan)
    work: np.ndarray | None = None  # 일할 곳 안이고 깊이가 있는 화소


def gripper_mask(irs: list[np.ndarray]) -> np.ndarray:
    """보기마다 같은 자리에 비치는 검은 그리퍼: 장면의 왼쪽 눈 영상 가운데 값이 어두운 곳을 7화소 넓힌다."""
    med = np.median(np.stack(irs), axis=0)
    return cv2.dilate((med < 30).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0


def median_depth(depths: list[np.ndarray]) -> np.ndarray:
    """버티기 장들의 깊이 가운데 값 (0은 빼고)."""
    stack = np.stack(depths).astype(np.float32)
    stack[stack <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(stack, axis=0)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def cloud(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (us - K[0, 2]) / K[0, 0] * depth
    y = (vs - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


def find_table(pts: np.ndarray, T_arm: np.ndarray, rng: np.random.Generator) -> Plane:
    n0 = T_arm[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    d0 = float(T_arm[2, 3])
    p = pts[pts[:, 2] > 0.05]
    near = p[np.abs(p @ n0 + d0) < 0.04]
    planes: list[Plane] = []
    rest = near
    for _ in range(3):
        if len(rest) < 500:
            break
        idx = rng.integers(0, len(rest), size=(300, 3))
        a, b, c = rest[idx[:, 0]], rest[idx[:, 1]], rest[idx[:, 2]]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n, axis=1)
        ok = norm > 1e-9
        n, a = n[ok] / norm[ok, None], a[ok]
        n *= np.sign(n @ n0)[:, None]
        good = n @ n0 > np.cos(np.radians(8))
        n, a = n[good], a[good]
        if len(n) == 0:
            break
        d = -np.einsum("ij,ij->i", n, a)
        sample = rest[rng.integers(0, len(rest), size=min(len(rest), 20000))]
        k = int(np.argmax((np.abs(sample @ n.T + d) < 0.0015).sum(axis=0)))
        inl = rest[np.abs(rest @ n[k] + d[k]) < 0.002]
        centroid = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
        nn = vt[2] if vt[2] @ n0 > 0 else -vt[2]
        plane = Plane(nn, -float(nn @ centroid), len(inl))
        planes.append(plane)
        rest = rest[np.abs(rest @ plane.n + plane.d) > 0.004]
    ok_planes = [
        q
        for q in planes
        if q.inliers > 0.03 * len(near)
        and abs(q.d - d0) < 0.025
        and q.n @ n0 > np.cos(np.radians(5))
    ]
    if not ok_planes:
        raise ValueError("책상 평면을 찾지 못했다")
    return max(ok_planes, key=lambda q: q.d)


def in_areas(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    cell = P @ T[:3, :3].T + T[:3, 3]
    out = np.zeros(P.shape[:-1], bool)
    for (x0, x1), (y0, y1) in AREAS:
        x, y = cell[..., 0], cell[..., 1]
        out |= (x > x0) & (x < x1) & (y > y0) & (y < y1)
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """바깥과 이어지지 않은 빈 곳을 채운다 (윗면 가운데 홈은 바닥이 5 ~ 10 mm로 띠 밖이다)."""
    h, w = mask.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = mask
    cv2.floodFill(pad, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    out = mask.copy()
    out[pad[1:-1, 1:-1] == 0] = 1
    return out


def rect_kernel(size: tuple[float, float], yaw: float, cell: float) -> np.ndarray:
    lc, wc = size[0] / cell, size[1] / cell
    r = int(np.ceil(np.hypot(lc, wc) / 2)) + 1
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[-lc / 2, -wc / 2], [lc / 2, -wc / 2], [lc / 2, wc / 2], [-lc / 2, wc / 2]])
    rot = corners @ np.array([[c, s], [-s, c]]) + r
    cv2.fillPoly(k, [np.round(rot * 16).astype(np.int32)], (1.0,), shift=4)
    return k


@lru_cache(maxsize=8192)
def kernels(size: tuple[float, float], yaw_key: int, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """(사각형, 둘레 띠 1.5 ~ 4 mm)를 같은 크기 판에. yaw_key는 돌림(rad) × 10⁴."""
    yaw = yaw_key / 1e4
    box = rect_kernel(size, yaw, cell)
    big = rect_kernel((size[0] + 0.008, size[1] + 0.008), yaw, cell)
    small = rect_kernel((size[0] + 0.003, size[1] + 0.003), yaw, cell)

    def centered(k: np.ndarray) -> np.ndarray:
        out = np.zeros_like(big)
        pad = (big.shape[0] - k.shape[0]) // 2
        out[pad : pad + k.shape[0], pad : pad + k.shape[1]] = k
        return out

    return centered(box), np.clip(big - centered(small), 0, 1)


def scores(
    maps: tuple[np.ndarray, ...], size: tuple[float, float], yaw: float, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    occ, partial, empty, occ_all = maps
    box, ring = kernels(size, round(yaw * 1e4), cell)

    def conv(m: np.ndarray, k: np.ndarray) -> np.ndarray:
        return cv2.filter2D(m, -1, k, borderType=cv2.BORDER_CONSTANT)

    s_occ = conv(occ, box)
    score = s_occ - 2.0 * conv(partial, box) - 3.0 * conv(empty, box) - 2.0 * conv(occ_all, ring)
    return score, s_occ


def fit_view(
    view: View,
    gripper: np.ndarray,
    block: tuple[float, float, float],
    rng: np.random.Generator | None = None,
) -> ViewFit:
    """한 장의 깊이에서 책상과 그 위에 놓인 블록 상자들 (카메라 좌표)."""
    rng = rng or np.random.default_rng(0)
    depth = np.where(gripper, 0.0, view.depth).astype(np.float32)
    P = cloud(depth, view.K)
    h_img, w_img = depth.shape
    plane = find_table(P[::3, ::3].reshape(-1, 3), view.T_arm, rng)
    has = depth > 0.05
    height = np.where(has, P @ plane.n + plane.d, np.nan)
    work = has & in_areas(P, view.T_arm)
    with np.errstate(invalid="ignore"):
        above = work & (height > 0.006) & (height < 0.08)
    out = ViewFit(plane, height=height, work=work)
    if above.sum() < 200:
        return out
    n = plane.n
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    p0 = -plane.d * n
    rel = P[above] - p0
    lo = np.array([(rel @ e1).min(), (rel @ e2).min()]) - 0.06
    hi = np.array([(rel @ e1).max(), (rel @ e2).max()]) + 0.06
    cols, rows = (np.ceil((hi - lo) / CELL).astype(int) + 1).tolist()
    cols, rows = cols + cols % 2, rows + rows % 2
    origin = p0 + lo[0] * e1 + lo[1] * e2
    cc, rr = np.meshgrid(np.arange(cols), np.arange(rows))
    claimed = np.zeros((rows, cols), bool)
    for band in bands(block):
        with np.errstate(invalid="ignore"):
            sel = work & (height >= band.lo) & (height <= band.hi)
        q = P[sel] - origin
        ci = np.round(np.stack([q @ e1, q @ e2], axis=1) / CELL).astype(int)
        ok = (ci[:, 0] >= 0) & (ci[:, 0] < cols) & (ci[:, 1] >= 0) & (ci[:, 1] < rows)
        occ = np.zeros((rows, cols), np.uint8)
        occ[ci[ok, 1], ci[ok, 0]] = 1
        occ = fill_holes(cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
        # 칸 가운데(윗면 높이)를 사진에 비춰: 본 칸, 빈 칸(광선이 책상까지 갔다), 모름(밖, 깊이 없음, 가림)
        cp = origin + (cc[..., None] * CELL) * e1 + (rr[..., None] * CELL) * e2 + band.top * n
        with np.errstate(all="ignore"):
            u = np.round(view.K[0, 0] * cp[..., 0] / cp[..., 2] + view.K[0, 2])
            v = np.round(view.K[1, 1] * cp[..., 1] / cp[..., 2] + view.K[1, 2])
        inside = (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img) & (cp[..., 2] > 0.05)
        hh = np.full((rows, cols), np.nan, np.float32)
        hh[inside] = height[v[inside].astype(int), u[inside].astype(int)]
        with np.errstate(invalid="ignore"):
            seen = inside & ~np.isnan(hh) & (hh < band.hi + 0.010)
            empty = seen & (hh < 0.004)
        occ_all = occ.astype(np.float32)
        occ[claimed] = 0
        maps = [
            occ.astype(np.float32),
            (seen & (occ == 0) & ~empty & ~claimed).astype(np.float32),
            (empty | claimed).astype(np.float32),
            occ_all,
        ]
        out.fits += _take_boxes(maps, seen, claimed, band, (origin, e1, e2, n))
    return out


def _take_boxes(
    maps: list[np.ndarray],
    seen: np.ndarray,
    claimed: np.ndarray,
    band: Band,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> list[Fit]:
    """점수가 가장 높은 사각형부터 하나씩 받는다. 받지 못한 자리는 막고 다음 후보를 본다 (여덟 번까지)."""
    origin, e1, e2, n = frame
    rows, cols = seen.shape
    area = band.size[0] * band.size[1] / CELL**2
    fits: list[Fit] = []
    failures = 0
    for _ in range(40):
        if maps[0].sum() < 0.25 * area:
            break
        coarse = tuple(
            cv2.resize(m, (cols // 2, rows // 2), interpolation=cv2.INTER_AREA) for m in maps
        )
        best: tuple[float, float, int, int] | None = None
        for yaw in np.radians(np.arange(0.0, 180.0, 3.0)):
            sc, so = scores(coarse, band.size, float(yaw), 2 * CELL)
            sc[so < 0.3 * area / 4] = -1e9  # 찬 칸이 넉넉한 자리만
            k = int(np.argmax(sc))
            if best is None or sc.flat[k] > best[0]:
                r2, c2 = divmod(k, cols // 2)
                best = (float(sc.flat[k]), float(yaw), r2, c2)
        if best is None or best[0] < -1e8:
            break
        yaw, r, c = _refine(maps, band, best[1], 2 * best[2] + 1, 2 * best[3] + 1)
        box, _ = kernels(band.size, round(yaw * 1e4), CELL)
        kr = box.shape[0] // 2
        mask = np.zeros((rows, cols), np.uint8)
        y0, x0 = r - kr, c - kr
        a0, b0 = max(y0, 0), max(x0, 0)
        a1, b1 = min(y0 + box.shape[0], rows), min(x0 + box.shape[1], cols)
        mask[a0:a1, b0:b1] = box[a0 - y0 : a1 - y0, b0 - x0 : b1 - x0] > 0.5
        m = mask > 0
        n_seen = float((seen & m).sum())
        fill = float((maps[0][m] > 0).sum()) / max(1.0, n_seen)
        seen_frac = n_seen / max(1.0, float(m.sum()))
        empty_frac = float(maps[2][m].sum()) / max(1.0, n_seen)
        if fill < 0.75 or seen_frac < 0.3 or empty_frac > 0.08:
            failures += 1
            if failures > 8:
                break
            core = cv2.erode(mask, np.ones((9, 9), np.uint8)) > 0
            maps[0][core] = 0
            maps[1][core] = 1
            continue
        x = np.cos(yaw) * e1 + np.sin(yaw) * e2
        if band.name == "flat":
            y, z = np.cross(n, x), n
        else:
            y, z = n, np.cross(x, n)
        center = origin + c * CELL * e1 + r * CELL * e2 + (band.top / 2) * n
        fits.append(Fit(band.name, center, np.stack([x, y, z], axis=1), fill, seen_frac))
        grown = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
        maps[0][grown] = 0
        maps[1][grown] = 0
        maps[2][m] = 1
        claimed |= grown
    return fits


def _refine(
    maps: list[np.ndarray], band: Band, yaw0: float, R0: int, C0: int
) -> tuple[float, int, int]:
    """1 mm 칸에서 둘레 ±4칸, ±3°(0.5° 간격)를 다시 본다."""
    rows, cols = maps[0].shape
    box, _ = kernels(band.size, round(yaw0 * 1e4), CELL)
    pad = box.shape[0] // 2 + 8
    y0, y1 = max(R0 - pad, 0), min(R0 + pad + 1, rows)
    x0, x1 = max(C0 - pad, 0), min(C0 + pad + 1, cols)
    crop = tuple(m[y0:y1, x0:x1] for m in maps)
    best = (-np.inf, yaw0, R0, C0)
    for yaw in yaw0 + np.radians(np.arange(-3.0, 3.01, 0.5)):
        sc, _ = scores(crop, band.size, float(yaw), CELL)
        wy0, wy1 = max(R0 - y0 - 4, 0), min(R0 - y0 + 5, sc.shape[0])
        wx0, wx1 = max(C0 - x0 - 4, 0), min(C0 - x0 + 5, sc.shape[1])
        win = sc[wy0:wy1, wx0:wx1]
        k = int(np.argmax(win))
        if win.flat[k] > best[0]:
            r, c = divmod(k, win.shape[1])
            best = (float(win.flat[k]), float(yaw), r + wy0 + y0, c + wx0 + x0)
    return best[1], best[2], best[3]


@dataclass
class Labeled:
    image: np.ndarray  # 설명 못 한 곳을 책상 밝기로 덮은 왼쪽 눈 영상 (BGR)
    lines: list[str]  # YOLO 분할 꼴
    fit: float  # 그린 블록과 깊이로 솟은 곳의 IoU (덮은 곳 밖). 쓰지 않을 장은 0
    blocks: int
    masked: float  # 덮은 화소 몫
    agree: float  # 위를 보는 면의 깊이 맞음 가운데 가장 낮은 것
    drawn: Drawn
    holes: np.ndarray


def label_view(view: View, gripper: np.ndarray, block: tuple[float, float, float]) -> Labeled:
    vf = fit_view(view, gripper, block)
    half = np.array(block) / 2
    blocks = [Block(f.center, f.R) for f in vf.fits]
    drawn = render(blocks, half, Camera(np.eye(4), view.K), view.depth.shape, (0.0, 0.0))
    assert drawn.depth is not None
    z = view.depth
    ids = drawn.ids.copy()
    # 그리퍼와, 그린 면보다 15 mm 넘게 앞에 있는 것(선 따위)에 가린 화소는 정답에서 뺀다
    ids[gripper | ((z > 0.05) & (z < drawn.depth - 0.015))] = 0
    agree = 1.0
    for number, face in enumerate(drawn.faces, start=1):
        normal = blocks[face["block"]].rotation[:, face["axis"]] * face["sign"]
        sel = (ids == number) & (z > 0.05)
        if normal @ vf.plane.n < 0.85 or sel.sum() < 300:
            continue
        agree = min(agree, float((np.abs(z[sel] - drawn.depth[sel]) < 0.004).mean()))
    # 블록 윗면 높이(누운 것 두께 -2.7 ~ +3.3 mm, 선 것 폭 -2.5 ~ +3.5 mm)로 솟았는데 그린 블록(9화소 넓힘)이
    # 덮지 않은 덩어리를 15화소 넓혀 덮는다. 옆면은 윗면 아래라 띠에 거의 들지 않는다
    height = vf.height if vf.height is not None else np.full(z.shape, np.nan)
    work = vf.work if vf.work is not None else np.zeros(z.shape, bool)
    thick, width = block[2], block[1]
    with np.errstate(invalid="ignore"):
        tops = ((height > thick - 0.0027) & (height < thick + 0.0033)) | (
            (height > width - 0.0025) & (height < width + 0.0035)
        )
        top = work & ~gripper & tops
        fg = work & ~gripper & (height > 0.006) & (height < 0.08)
    mask = ids > 0
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    left = cv2.morphologyEx(
        (top & ~grown).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    count, lab, stats, _ = cv2.connectedComponentsWithStats(left)
    holes = np.zeros(z.shape, bool)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_HOLE_PX:
            holes |= lab == i
    holes = cv2.dilate(holes.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    ids[holes] = 0
    image = cv2.cvtColor(view.ir, cv2.COLOR_GRAY2BGR)
    if holes.any():
        table = work & ~fg & ~gripper & ~holes
        shade = int(np.median(view.ir[table])) if table.any() else int(np.median(view.ir))
        soft = cv2.GaussianBlur(holes.astype(np.float32), (11, 11), 0)[..., None]
        image = (image * (1 - soft) + shade * soft).astype(np.uint8)
    final = Drawn(ids, drawn.faces, drawn.depth)
    h, w = z.shape
    lines = label_lines(final, (0, 0, w, h))
    keep = ~holes
    m, f_ = (ids > 0) & keep, fg & keep
    valid = cv2.dilate(f_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    iou = float((m & valid).sum() / max(1, (m | f_).sum())) if m.any() else 0.0
    return Labeled(
        image=image,
        lines=lines,
        fit=iou if agree >= MIN_AGREE else 0.0,
        blocks=len(blocks),
        masked=float(holes.mean()),
        agree=agree,
        drawn=final,
        holes=holes,
    )
