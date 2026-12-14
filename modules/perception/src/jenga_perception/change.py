"""바뀜 보고: 손짓(톡, 밀기의 걸음) 앞뒤의 같은 자세 두 장에서 층·블록마다 움직인 양 (2026-12-11 걸음 0 고침).

옆 보기 읽기(`jenga_perception.side`)로 잰다: 앞 장에서 층 띠를 장으로 찾아 트윈의 층에 짝짓고, 뒤 장에서 띠마다 옮김을
잰다 (끝면 층은 블록 폭쯤의 창마다, 민무늬 긴 옆면 층은 블록 끝 가장자리로). 호모그래피로 공통 움직임을 빼지 않는다: 12-11
실물에서 그 셈이 탑이 같이 밀린 것을 지워 9층 −1 톡 셋(8 ~ 12층 12 ~ 17 mm)을 0.04 mm로 읽었다. 카메라가 밀려 돈 것과
탑이 통째로 밀린 것은 한 장으로 다 가를 수 없다: 판단이 과녁과 이웃 층의 차, 먼 보기의 아래층·책상 기준으로 가른다. 문턱으로
"움직였다"를 가르지 않는다 (판단은 응답의 꼴을 배운다).

`ChangeLooks`가 `Look` before·change에 답한다: before는 잇단 장이 멈출 때까지 받아 view 이름으로 잡아 두고 그 장을 옆 보기로
읽어 둔다. change는 지금 장을 그 앞 장과 견준다. 장은 `Shots`(실물은 `bus_shots`: horibot 카메라 모듈의 장 묻기와 찍은 때의
팔 셈 카메라 자리, horibot 0053·0054)에서 온다. 팔 셈 카메라 자리와 트윈은 방향과 층 차례의 어림으로만 쓴다. 앞 장을 옆
보기로 읽지 못했으면(장면이 없거나 층 띠를 못 찾음) change는 `unaligned`를 단다. 물음에 장면이 있으면 before·change 모두 그
장이 잘 보였나(`jenga_perception.quality`)를 재어 답에 싣고, 트윈과 맞는 몫이 match_min 아래면 `depth_sparse`를 단다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from horibot_bus.calibration import Calibration
from horibot_bus.camera import Camera

from horilab_msgs import Pose
from horilab_vision.depth import median_depth
from horilab_vision.motion import still
from jenga_msgs import Look, SceneState, Seen, SeenQuality, SeenWarning, TwinFix
from jenga_perception.hold import HoldError, depth_of, image_of, lens_matrix
from jenga_perception.quality import twin_quality
from jenga_perception.side import Side, block_moves, read_side, side_fix, side_moves
from jenga_perception.twin import twin_fix

SEARCH_MM = 25.0
"""change에서 층 띠 옮김을 찾는 폭 [mm]: 보며 밀기가 팔을 16 mm까지 보내고 탑이 밀리면 더 옮겨 보인다"""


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


def bus_shots(
    camera: Camera,
    calibration: Calibration,
    settle: Callable[[], float | None] | None = None,
) -> Shots:
    """실물 장: horibot 카메라 모듈에 장(깊이, 왼쪽 눈 영상)을 묻고, 마지막 장을 찍은 때의 카메라 자리를
    캘리브레이션 도우미로 셈한다 (로봇 상태의 링크 × 값 묶음의 손-눈, horibot 0054의 5). `settle`이 있으면 그것이 낸
    때(가라앉은 창, `jenga_perception.settle`) 뒤의 장을, 없거나 None을 내면 지금 뒤의 장을 묻는다."""

    def take(count: int, tag: str) -> Shot:
        after = settle() if settle is not None else None
        frames = camera.frames(count, after_ms=after, streams=["depth", "left"], tag=tag)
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
    - change: 장 count_change개를 받아 마지막 장을 그 view의 앞 장과 견준다 (옆 보기 읽기, 장면은 before의 것, 없으면
      `Look.scene`). 앞 장을 옆 보기로 읽지 못했으면 `unaligned`를 단다.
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
        self.sides: dict[str, Side | None] = {}
        """view → 잡아 둔 앞 장을 옆 보기로 읽은 것 (못 읽었으면 None)"""

    def _side(self, shot: Shot, scene: SceneState | None) -> Side | None:
        if scene is None:
            return None
        blocks = [(b.id, b.pose.to_matrix()) for b in scene.blocks]
        return read_side(shot.grays[-1], shot.K, shot.T_cam, blocks, self.half)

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
            side = self._side(shot, q.scene)
            if q.what == "before":
                self.before[q.view] = shot
                self.sides[q.view] = side
            quality, fix, warned = self.judged(shot, q.scene, fit=True)
            if fix is None and side is not None:
                fix = side_fix(side)  # 깊이가 없는 가까운 장: 층 띠로 높이만 맞춘다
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
            side = self.sides.get(q.view)
            if side is None and q.scene is not None:
                side = self.sides[q.view] = self._side(ref, q.scene)
            # 보며 밀기는 카메라가 팔과 같이 트윈 끝면 너머까지(gap 6 + reach 10 mm) 가서, 가만있는 층도 그만큼 옮겨 보인다
            moves = (
                None
                if side is None
                else block_moves(side, side_moves(side, shot.grays[-1], max_mm=SEARCH_MM))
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
