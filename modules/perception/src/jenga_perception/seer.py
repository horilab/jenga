"""보기 하나를 셈한다 (0003의 4, 0006의 1): 버티기(`Hold`)와 물음(`Look`)에서 답(`Seen`)을 낸다.

버스를 모른다. 인식 모듈(`jenga_perception.module`)이 카메라 모듈에서 받은 버티기를 넣고, 시험은 그린 장이나 기록한
장을 넣는다.

- 먼 보기(pick_area, tower, whole, end_face, out_end): `far.see_far`. 집는 자리는 집는 자리 상자, 그 밖은 탑 자리 상자로 본다.
- 가까운 보기(near): 가운데 장 하나로 `near.see_near` (걸음 1: 장 하나로 잰다). 첫 걸음은 분할 모델의 윗면 조각이고,
  모델이 없으면 깊이 상자다.
- 놓은 블록 재기(placed): 가운데 장 하나로 `placed.measure_placed`.
- 장 하나의 윗면 높이는 과녁 가운데 z + 잰 두께의 반(`near.TOP`)이다: 과녁 자세의 높이가 맞아야 윗면 평면에 편 영상의
  크기가 맞는다 (흐름이 잰 탑 높이로 준다).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np

from horilab_msgs import Pose
from horilab_vision.models import Piece
from jenga_msgs import Look, NearFound, PlacedFound, Seen
from jenga_perception.far import CLASSES, pick_region, see_far, tower_region
from jenga_perception.hold import Hold
from jenga_perception.near import TOP, Shot, see_near
from jenga_perception.placed import Slot, measure_placed
from jenga_tower import JengaParams, TowerGeometry

Predict = Callable[[np.ndarray], list[Piece]]
"""사진(BGR) 한 장 → 조각 (사진 크기 마스크, 부류, 점수). 모델은 뜰 때 한 번 읽어 둔다."""


class SeerError(RuntimeError):
    """이 보기를 셈할 수 없다 (까닭)."""


def yaw_of(T: np.ndarray) -> float:
    """블록 길이 방향(블록 x)의 셀 xy 방향 [rad]."""
    return math.atan2(float(T[1, 0]), float(T[0, 0]))


def one_shot(hold: Hold, top: float) -> tuple[Shot, int]:
    """버티기의 가운데 장 하나의 사진과 그 차례."""
    k = len(hold.images) // 2
    image = hold.images[k]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return Shot(gray, hold.depths[k].astype(np.float32), hold.T_cam, hold.K, top), k


def _mm(xy: np.ndarray | None) -> list[float] | None:
    return None if xy is None else [round(float(v) * 1000, 3) for v in xy]


class Seer:
    """보기를 셈한다. 모델(`predict`)은 뜰 때 한 번 읽어 넣는다. 없으면 먼 보기를 하지 못하고 가까운 보기는 깊이
    상자로만 찾는다."""

    def __init__(
        self,
        params: JengaParams,
        *,
        predict: Predict | None = None,
        model: str | None = None,
        top_class: int = CLASSES.index("top"),
    ) -> None:
        self.params = params
        self.geom = TowerGeometry(params)
        self.predict = predict
        self.model = model
        """쓴 모델 판 (이름@지문 앞 12자)"""
        self.top_class = top_class
        """모델의 윗면 부류 번호"""

    def see(self, look: Look, hold: Hold) -> Seen:
        """버티기 하나로 본다."""
        if look.what in ("near", "placed"):
            assert look.target is not None  # Look이 막는다
            T = look.target.to_matrix()
            shot, k = one_shot(hold, float(T[2, 3]) + TOP / 2)
            seen = Seen(
                t_ms=hold.t_ms,
                camera=Pose.from_matrix(hold.T_cam),
                model=self.model,
                frames=[hold.frames[k]],
            )
            if look.what == "near":
                return seen.model_copy(update={"near": self._near(T, shot, hold.images[k])})
            return seen.model_copy(update={"placed": self._placed(T, look.neighbours, shot)})
        if self.predict is None:
            raise SeerError("분할 모델 없이 먼 보기를 할 수 없다")
        region = (
            pick_region(self.params)
            if look.what == "pick_area"
            else tower_region(self.geom, self.params)
        )
        return see_far(hold, self.predict, self.params, region, model=self.model).seen

    def _near(self, T: np.ndarray, shot: Shot, image: np.ndarray) -> NearFound:
        tops = None
        if self.predict is not None:
            tops = [(p.mask, p.score) for p in self.predict(image) if p.cls == self.top_class]
        v = see_near(shot, T[:2, 3], yaw_of(T), tops)
        vis = v.fit.get("face_vis")
        return NearFound(
            found=v.found,
            why=v.why,
            groove_mm=_mm(v.groove_xy),
            block_mm=_mm(v.block_xy),
            yaw_deg=None if v.yaw is None else round(math.degrees(v.yaw), 3),
            first=v.first,
            face_vis=None if vis is None else min(1.0, max(0.0, float(vis))),
        )

    @staticmethod
    def _placed(T: np.ndarray, neighbours: list[Pose], shot: Shot) -> PlacedFound:
        aim = Slot(T[:2, 3].copy(), yaw_of(T), "놓은 블록")
        others = []
        for i, pose in enumerate(neighbours):
            N = pose.to_matrix()
            others.append(Slot(N[:2, 3].copy(), yaw_of(N), f"이웃 {i}"))
        v = measure_placed(shot, aim, others)
        return PlacedFound(
            found=v.found,
            why=v.why,
            to_aim_mm=None if v.to_aim_mm is None else [round(x, 3) for x in v.to_aim_mm],
            to_aim_deg=None if v.to_aim_deg is None else round(v.to_aim_deg, 3),
            in_photo_mm=None if v.in_photo_mm is None else [round(x, 3) for x in v.in_photo_mm],
            in_photo_deg=None if v.in_photo_deg is None else round(v.in_photo_deg, 3),
            neighbours=sum(1 for r in v.neighbours if r.reliable),
        )
