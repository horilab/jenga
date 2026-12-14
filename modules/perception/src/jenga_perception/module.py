"""보기 모듈 (0003의 1·4, 2026-12-12 실물 묶음): 게임의 "보라"(`Look`)에 버스로 답한다.

    python -m jenga_perception [--params params] [--model models/far-view] [--camera wrist] [--robot horibot]

띄우개가 띄운다. horibot 카메라 모듈과 캘리브레이션 모듈이 같은 라우터에 떠 있어야 한다.

- 키 `<응용>/perception/look`(`jenga_msgs.look_key`)에서 묻고 답한다. 답마다 `<응용>/perception/seen`으로 다시 낸다:
  묻고 답은 기록기에 가지 않는다 (0003의 6).
- 장은 물음을 받은 뒤 팔이 가라앉은 창(0.3 s 동안 관절마다 0.10° 안, horibot 0053의 3) 뒤에 찍힌 것만 쓴다
  (`jenga_perception.settle`). 이미 서 있었으면 물은 때 뒤의 장이다.
- 먼 보기(pick_area, tower, whole, end_face, out_end): 물음을 받은 뒤 찍힌 버티기 하나(`bus_hold`, 장 수는 물음의
  frames나 params `[look] frames`) → 사진마다 책상 평면으로 카메라 자리 고침 → 분할 모델 + 깊이 상자(`see_far`). 고친
  양이 한계를 넘으면(`fix.too_large`) 블록을 내지 않고 `table_height`를 단다: 다른 자리에서 다시 보는 것은 판단이
  고른다 (jenga CLAUDE.md). 볼 곳은 물음에 장면이 있으면 그 블록들 둘레, 없으면 값 파일의 탑 자리를 FIRST_PAD만큼 넓힌
  곳이다 (사람이 쌓은 탑은 설계 자리에서 벗어난다, 2026-12-12).
- 바뀜 보기(before, change, twin): `ChangeLooks` (보며 밀기의 걸음 장).
- 분할 모델은 뜰 때 한 번 읽는다 (jenga CLAUDE.md).
"""

from __future__ import annotations

import argparse
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zenoh
from pydantic import ValidationError

from horilab_runtime import Module
from jenga_msgs import Look, Seen, SeenWarning, look_key, seen_key
from jenga_perception.change import ChangeLooks
from jenga_perception.far import Region, Segment, pick_region, see_far, tower_region
from jenga_perception.hold import Hold
from jenga_tower import JengaParams, TowerGeometry, load_params

FAR = ("pick_area", "tower", "whole", "end_face", "out_end")
"""먼 보기 (분할 모델 + 깊이)"""
FIRST_PAD = 0.080
"""장면 없이 탑을 볼 때 값 파일의 탑 볼 곳을 사방으로 넓히는 양 [m]: 12-12 사용자가 다시 쌓은 탑은 설계 자리에서
16 mm 벗어났다. 사람이 쌓는 곳은 더 벗어날 수 있다"""
SCENE_PAD = 0.020
"""장면이 있을 때 그 블록들 둘레를 넓히는 양 [m] (블록 반 크기 밖으로)"""


@dataclass(frozen=True)
class Held:
    """먼 보기의 버티기: 장과 책상 평면으로 고친 카메라 자리, 고친 양이 한계를 넘었는지."""

    hold: Hold
    too_large: bool


HoldTaker = Callable[[str, int], Held]
"""버티기 받기: (이름표, 장 수) → `Held`. 실물은 `bus_hold`, 시험은 가짜"""


class Looker:
    """`Look` → `Seen`. 버스와 떨어진 셈이라 시험은 가짜 버티기와 가짜 분할을 꽂는다."""

    def __init__(
        self,
        params: JengaParams,
        hold: HoldTaker,
        segment: Segment,
        changes: ChangeLooks,
        model: str | None = None,
    ) -> None:
        self.p = params
        self.hold = hold
        self.segment = segment
        self.changes = changes
        self.model = model
        self._lock = threading.Lock()
        """물음은 하나씩 답한다 (카메라와 그래픽카드를 같이 쓰지 않는다)"""

    def region(self, q: Look) -> Region:
        if q.what == "pick_area":
            return pick_region(self.p)
        if q.scene is not None and q.scene.blocks:
            reach = float(np.linalg.norm([self.p.block.length, self.p.block.width])) / 2
            xyz = np.array([b.pose.xyz_mm for b in q.scene.blocks]) * 1e-3
            lo = xyz.min(axis=0) - (reach + SCENE_PAD)
            hi = xyz.max(axis=0) + (reach + SCENE_PAD)
            lo[2] = tower_region(TowerGeometry(self.p), self.p).lo[2]
            hi[2] += 3 * self.p.block.thickness
            return Region(lo, hi)
        base = tower_region(TowerGeometry(self.p), self.p)
        pad = np.array([FIRST_PAD, FIRST_PAD, 0.0])
        return Region(base.lo - pad, base.hi + pad)

    def answer(self, q: Look) -> Seen:
        with self._lock:
            if q.what not in FAR:
                return self.changes.answer(q)
            held = self.hold(f"{q.view}/{q.what}", q.frames or self.p.look.frames)
            if held.too_large:
                warnings: list[SeenWarning] = ["table_height"]
                return Seen(
                    t_ms=held.hold.t_ms,
                    warnings=warnings,
                    model=self.model,
                    frames=list(held.hold.frames),
                )
            return see_far(held.hold, self.segment, self.p, self.region(q), model=self.model).seen


def serve(m: Module, looker: Looker) -> zenoh.Queryable[None]:
    """`Look`을 받아 답하는 키를 낸다. 답마다 `Seen`을 기록 키로 다시 낸다."""

    def on_query(query: zenoh.Query) -> None:
        try:
            payload = query.payload
            if payload is None:
                raise ValueError("물음에 내용이 없다")
            q = Look.model_validate_json(payload.to_bytes())
            seen = looker.answer(q)
        except (ValidationError, ValueError) as error:
            query.reply_err(f"보라: {error}")
            return
        except Exception as error:  # 카메라·인식 오류: 게임이 실패한 보기로 남기고 이어 간다
            query.reply_err(f"보라 실패: {type(error).__name__}: {error}")
            return
        query.reply(query.key_expr, seen.model_dump_json())
        m.publish(seen_key(m.app), seen)

    return m.session.declare_queryable(look_key(m.app), on_query)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jenga_perception",
        description="보기 모듈 (jenga 0003의 4): 게임의 Look에 버스로 답한다. 띄우개가 띄운다",
    )
    parser.add_argument("--params", type=Path, default=Path("params"), help="값 파일 폴더")
    parser.add_argument("--model", type=Path, default=Path("models") / "far-view", help="분할 모델")
    parser.add_argument("--camera", default="wrist", help="horibot 카메라 이름")
    parser.add_argument("--robot", default="horibot", help="horibot 로봇 이름 (카메라 자리 셈)")
    args = parser.parse_args(argv)

    from horibot_bus.calibration import Calibration
    from horibot_bus.camera import Camera

    from horilab_vision.models import load_seg
    from jenga_perception.change import bus_shots
    from jenga_perception.hold import bus_hold
    from jenga_perception.settle import bus_state_watch

    params = load_params(args.params / "jenga.toml")
    spec, model = load_seg(args.model)
    half = np.array([params.block.length, params.block.width, params.block.thickness]) / 2

    def segment(image: np.ndarray) -> list:  # type: ignore[type-arg]
        return model.predict(image, threshold=params.look.min_score)

    with (
        Module.from_env() as m,
        Calibration(
            m.session, sender=m.name, robot=args.robot, cameras=(args.camera,)
        ) as calibration,
    ):
        camera = Camera(m.session, args.camera, sender=m.name)
        # 팔이 정말 선 뒤의 장만 쓴다 (horibot 0053의 3 가라앉은 창, jenga_perception.settle)
        watch, state_subscriber = bus_state_watch(m.session, args.robot)

        def hold(tag: str, count: int) -> Held:
            live = bus_hold(
                camera, calibration, after_ms=watch.settled_after(), count=count, tag=tag
            )
            return Held(live.hold, bool(live.fix.too_large))

        changes = ChangeLooks(
            bus_shots(camera, calibration, settle=watch.settled_after),
            half,
            match=params.look.match,
            match_min=params.look.depth_match_min,
        )
        looker = Looker(params, hold, segment, changes, model=spec.version)
        queryable = serve(m, looker)
        m.ready(f"보기: 카메라 {args.camera}, 모델 {spec.version}")
        try:
            m.stopping.wait()
        finally:
            queryable.undeclare()
            state_subscriber.undeclare()
    return 0
