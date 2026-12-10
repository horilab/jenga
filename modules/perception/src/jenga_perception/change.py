"""바뀜 보고: 톡 치기(또는 다른 손짓) 앞뒤의 같은 자세 두 장에서 블록마다 움직인 양 (jenga
`build/push-2026-12-09/analysis-2026-12-10.md`의 "톡 치고 보기", 2026-12-10 사용자 동의).

1. 같은 자세 두 장의 움직임(`horilab_vision.motion.same_pose_motion`, 화소마다 mm).
2. 블록 영역: 장면(트윈)의 블록 자세를 그 카메라 자세로 장에 그린다 (`horilab_vision.render`, 가림 포함).
   가장자리는 흐름이 이웃으로 번지므로 erode_px만큼 깎는다. 화소 → mm 눈금은 그린 면까지의 거리다: 톡 자세는 탑
   옆면을 7 ~ 9 cm에서 봐 D405 깊이가 성기다 (12-09: 9 ~ 10 cm에서 탑 쪽 화소의 10 ~ 18 %). 트윈 자리 오차 2 ~ 3 mm는
   눈금의 3 % 안팎이다.
3. 블록마다 믿을 화소의 움직임 가운데 값(장 가로·세로 mm)과 흩어짐을 낸다. 문턱으로 "움직였다"를 가르지 않는다:
   판단은 과녁 대비 몫, 떼면 돌아오나 같은 꼴을 데이터로 배운다 (같은 문서의 "판단은 몇 mm 문턱이 아니다").
장의 가로·세로만 잰다. 카메라 쪽(깊이) 움직임은 따로다.

`ChangeLooks`가 `Look` before·change에 답한다: before는 잇단 장이 멈출 때까지 받아 view 이름으로 잡아 두고, change는
지금 장을 그 앞 장과 견준다. 장은 `Shots`(실물은 `bus_shots`: horibot 카메라 모듈의 장 묻기와 찍은 때의 팔 셈 카메라
자리, horibot 0053·0054)에서 온다. 톡 자세에서는 책상이 장에 없을 수 있어 책상 평면 고침을 하지 않는다: 움직임 셈은
같은 자세 두 장이라 카메라 자리가 들지 않고, 카메라 자리는 블록 영역을 그리는 데만 쓴다. 물음에 장면이 있으면
before·change 모두 그 장이 잘 보였나(`jenga_perception.quality`)를 재어 답에 싣고, 트윈과 맞는 몫이 match_min 아래면
`depth_sparse`를 단다: 판단이 그것을 보고 다른 방식으로 다시 본다 (2026-12-11).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from horibot_bus.calibration import Calibration
from horibot_bus.camera import Camera

from horilab_msgs import Pose
from horilab_vision.depth import median_depth
from horilab_vision.motion import Motion, same_pose_motion, still
from horilab_vision.render import Block, Drawn, render
from horilab_vision.render import Camera as RenderCamera
from jenga_msgs import BlockMove, Look, SceneState, Seen, SeenQuality, SeenWarning, TwinFix
from jenga_perception.hold import HoldError, depth_of, image_of, lens_matrix
from jenga_perception.quality import twin_quality
from jenga_perception.twin import twin_fix


def block_motions(
    motion: Motion,
    drawn: Drawn,
    ids: Sequence[int],
    min_pixels: int = 200,
    erode_px: int = 6,
) -> list[BlockMove]:
    """블록마다(보이는 면들의 화소) 움직임. ids[i]는 그린 블록 i의 장면 번호이고, 믿을 화소가 min_pixels보다 적은
    블록은 뺀다."""
    block_of_face = np.zeros(len(drawn.faces) + 1, np.int32) - 1
    for k, face in enumerate(drawn.faces, start=1):
        block_of_face[k] = face["block"]
    block_ids = block_of_face[drawn.ids]
    kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
    out = []
    for index, block in enumerate(ids):
        region = cv2.erode((block_ids == index).astype(np.uint8), kernel) > 0
        use = region & motion.valid
        n = int(use.sum())
        if n < min_pixels:
            continue
        vec = motion.mm[use]
        med = np.median(vec, axis=0)
        mag = np.linalg.norm(vec - med, axis=1)
        out.append(
            BlockMove(
                block=block,
                u_mm=float(med[0]),
                v_mm=float(med[1]),
                spread_mm=float(np.percentile(mag, 90) - np.percentile(mag, 10)),
                pixels=n,
            )
        )
    return out


def moves_between(
    before: np.ndarray,
    after: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    camera: np.ndarray,
    blocks: Sequence[tuple[int, np.ndarray]],
    half: np.ndarray,
    ignore: np.ndarray | None = None,
) -> list[BlockMove] | None:
    """`Look` change의 셈: 같은 자세 두 장(회색), 앞 장 깊이 [m], 렌즈 K, 카메라 자세(카메라 → 셀, 4×4), 장면
    블록(번호, 자세 4×4, m)과 블록 반 크기로 블록마다 움직인 양. 카메라 맞춤이 안 되면 None. 화소 → mm 눈금은 그린
    블록 면까지의 거리이고, 블록이 없는 화소만 잰 깊이다."""
    boxes = [Block(np.asarray(T[:3, 3], float), np.asarray(T[:3, :3], float)) for _, T in blocks]
    drawn = render(boxes, half, RenderCamera(camera, K), (before.shape[0], before.shape[1]))
    z = depth
    if drawn.depth is not None:
        z = np.where(np.isfinite(drawn.depth), drawn.depth, depth).astype(np.float32)
    motion = same_pose_motion(before, after, z, float(K[0, 0]), ignore)
    if motion is None:
        return None
    return block_motions(motion, drawn, [i for i, _ in blocks])


@dataclass(frozen=True)
class Shot:
    """같은 자세에서 잇달아 받은 장."""

    grays: tuple[np.ndarray, ...]
    """왼쪽 눈 영상 (회색)"""
    depths: tuple[np.ndarray, ...]
    """깊이 [m] (0은 없음)"""
    K: np.ndarray
    """깊이와 왼쪽 눈 영상이 같이 쓰는 렌즈 값 (3×3)"""
    T_cam: np.ndarray
    """찍은 때의 카메라 자세 (카메라 → 셀, 4×4, m)"""
    t_ms: int
    """마지막 장의 찍은 때 (버스 시각)"""
    frames: tuple[str, ...]
    """장 이름 (기록에서 찾는다)"""


class Shots(Protocol):
    """지금 뒤에 찍힌 장 count개를 받는다. tag는 카메라 기록에 남는 이름표다."""

    def __call__(self, count: int, tag: str) -> Shot: ...


def bus_shots(camera: Camera, calibration: Calibration) -> Shots:
    """실물 장: horibot 카메라 모듈에 지금 뒤의 장(깊이, 왼쪽 눈 영상)을 묻고, 마지막 장을 찍은 때의 카메라 자리를
    캘리브레이션 도우미로 셈한다 (로봇 상태의 링크 × 값 묶음의 손-눈, horibot 0054의 5)."""

    def take(count: int, tag: str) -> Shot:
        frames = camera.frames(count, streams=["depth", "left"], tag=tag)
        if not frames:
            raise HoldError("장이 오지 않았다")
        grays, depths = [], []
        for frame in frames:
            depth, left = frame.planes.get("depth"), frame.planes.get("left")
            if depth is None or left is None:
                raise HoldError(
                    f"장 {frame.frame}: 깊이와 왼쪽 눈 영상이 다 오지 않았다 ({sorted(frame.planes)})"
                )
            depths.append(depth_of(depth))
            grays.append(cv2.cvtColor(image_of(left), cv2.COLOR_BGR2GRAY))
        last = frames[-1]
        arm = calibration.pose_at(camera.camera, last.captured_ms)
        return Shot(
            grays=tuple(grays),
            depths=tuple(depths),
            K=lens_matrix(arm.values, last.planes["depth"].head.mode),
            T_cam=np.asarray(arm.camera, float),
            t_ms=round(last.captured_ms),
            frames=tuple(str(frame.frame) for frame in frames),
        )

    return take


class ChangeLooks:
    """톡 치고 보기의 `Look` before·change에 답한다. 판 도구와 (뒤에) 인식 모듈이 띄운다.

    - before: 장 count_before개를 받아 잇단 장이 다 멈췄으면(`still`) 잡아 둔다. 멈추지 않았으면 tries번까지 다시 받고,
      그래도 아니면 마지막 것을 잡아 두고 `moving`을 단다.
    - change: 장 count_change개를 받아 마지막 장을 그 view의 앞 장과 견준다 (`moves_between`, 장면은 `Look.scene`).
      맞추지 못하면 `unaligned`를 단다.
    - twin: before처럼 받되 잡아 두지 않는다 (다시 보기).
    - 장면이 있으면 셋 다 잘 보였나를 잰다 (받은 장들의 깊이를 겹쳐서, match는 params `[look] match_mm`). 맞는 몫이
      match_min(`[look] depth_match_min`) 아래면 `depth_sparse`를 달고, 아니면 before·twin은 그 장으로 트윈 옮김
      (`jenga_perception.twin`)도 낸다. 장 수는 물음의 frames가 있으면 그것이다.
    """

    def __init__(
        self,
        shots: Shots,
        half: np.ndarray,
        *,
        match: float,
        match_min: float,
        count_before: int = 3,
        count_change: int = 2,
        tries: int = 4,
    ) -> None:
        self.shots = shots
        self.half = np.asarray(half, float)
        self.match = match
        self.match_min = match_min
        self.count_before = count_before
        self.count_change = count_change
        self.tries = tries
        self.before: dict[str, Shot] = {}
        """view → 잡아 둔 앞 장"""

    def judged(
        self, shot: Shot, scene: SceneState | None, fit: bool
    ) -> tuple[SeenQuality | None, TwinFix | None, list[SeenWarning]]:
        """장면이 있으면 그 장의 잘 보였나와, fit이면 트윈 옮김 (맞는 몫이 match_min 넘을 때만). 장면이 없으면 None."""
        if scene is None:
            return None, None, []
        blocks = [b.pose.to_matrix() for b in scene.blocks]
        depth = median_depth(shot.depths)
        quality = twin_quality(
            shot.grays[-1], depth, shot.K, shot.T_cam, blocks, self.half, self.match
        )
        if quality.depth_match is not None and quality.depth_match < self.match_min:
            return quality, None, ["depth_sparse"]
        fix = twin_fix(depth, shot.K, shot.T_cam, blocks, self.half, self.match) if fit else None
        return quality, fix, []

    def _settled(self, count: int, tag: str) -> tuple[Shot, bool]:
        shot = self.shots(count, tag)
        for _ in range(self.tries - 1):
            if all(still(a, b) for a, b in zip(shot.grays, shot.grays[1:], strict=False)):
                return shot, True
            shot = self.shots(count, tag)
        return shot, all(still(a, b) for a, b in zip(shot.grays, shot.grays[1:], strict=False))

    def answer(self, q: Look) -> Seen:
        if q.what in ("before", "twin"):
            shot, ok = self._settled(q.frames or self.count_before, f"{q.view}/{q.what}")
            if q.what == "before":
                self.before[q.view] = shot
            quality, fix, warned = self.judged(shot, q.scene, fit=True)
            warnings: list[SeenWarning] = [] if ok else ["moving"]
            warnings += warned
            return Seen(
                t_ms=shot.t_ms,
                camera=Pose.from_matrix(shot.T_cam),
                frames=list(shot.frames),
                still=ok,
                warnings=warnings,
                quality=quality,
                fix=fix,
            )
        if q.what == "change":
            ref = self.before.get(q.view)
            if ref is None:
                raise ValueError(f"{q.view}의 앞 장이 없다: before를 먼저 묻는다")
            shot, ok = self._settled(self.count_change, f"{q.view}/change")
            blocks = [] if q.scene is None else [(b.id, b.pose.to_matrix()) for b in q.scene.blocks]
            moves = moves_between(
                ref.grays[-1], shot.grays[-1], ref.depths[-1], ref.K, ref.T_cam, blocks, self.half
            )
            quality, _, sparse = self.judged(shot, q.scene, fit=False)
            warned: list[SeenWarning] = [] if ok else ["moving"]
            if moves is None:
                warned.append("unaligned")
            warned += sparse
            return Seen(
                t_ms=shot.t_ms,
                camera=Pose.from_matrix(shot.T_cam),
                frames=list(shot.frames),
                moves=moves or [],
                still=ok,
                warnings=warned,
                quality=quality,
            )
        raise ValueError(f"이 보기는 before, change, twin만 답한다: {q.what}")
