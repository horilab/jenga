"""인식 모듈 (0003의 4, 걸음 3): 띄우개가 `python -m jenga_perception`으로 띄운다. 보라(`Look`)에 버스로 답한다.

- `<응용>/perception/look`에서 묻고 답한다 (`horilab_runtime.keys.perception`): 물음은 `Look`(JSON), 답은 `Seen`이다.
  보지 못하면 까닭을 오류 답으로 낸다.
- 물음마다: 노출을 보기에 맞추고(먼 보기 / 가까운 보기·놓은 뒤 위 보기, 바뀔 때만) → 팔이 가라앉은 창을 기다리고
  (`settle`) → 그 창의 시작 + 노출의 반 + 10 ms 뒤의 장을 그 노출로만 카메라 모듈에 묻고(`hold.bus_hold`) → 책상
  평면으로 카메라 자리를 고친 뒤 책상 관측을 캘리브레이션 모듈에 낸다 → 고친 양이 한계를 넘으면 본 것 없이
  경고(`camera_fix`)만, 아니면 셈한다 (`seer.Seer`).
- 물음은 받은 차례로 하나씩 셈한다 (모델은 하나이고 팔은 한 자세에 선다): 받는 쪽은 줄에 넣기만 한다.
- 모델은 뜰 때 한 번 읽는다 (`models/far-view`). 대결 중에 돌아 NAS를 부르지 않는다 (0008의 8).
"""

from __future__ import annotations

import queue
import threading
from types import TracebackType
from typing import Protocol, Self

import zenoh
from horibot_bus import bus
from horibot_bus.calibration import Calibration, CalibrationError
from horibot_bus.camera import Camera, CameraError, CameraTimeout
from pydantic import ValidationError

from horilab_msgs import Pose
from horilab_runtime import keys
from jenga_msgs import Look, Seen
from jenga_perception.hold import HoldError, bus_hold, observe_plane
from jenga_perception.seer import Seer, SeerError
from jenga_perception.settle import Settle, SettleTimeout
from jenga_tower.params import LookValues

AFTER_MS = 10.0
"""가라앉은 창의 시작 + 노출의 반에 더하는 몫 [ms] (horibot 0053의 3)"""
STOP_S = 5.0

NOT_SEEN = (
    ValidationError,
    ValueError,
    HoldError,
    SeerError,
    SettleTimeout,
    CameraError,
    CameraTimeout,
    CalibrationError,
)
"""보지 못한 까닭: 오류 답으로 돌려준다 (그 밖은 모듈의 결함이라 죽는다)"""


class Host(Protocol):
    """인식이 쓰는 모듈 틀(`horilab_runtime.Module`)의 몫."""

    @property
    def session(self) -> zenoh.Session: ...

    @property
    def app(self) -> str: ...

    @property
    def name(self) -> str: ...


class Perception:
    """모듈 안에서 보라에 답한다. `with` 문 동안 답한다."""

    def __init__(
        self,
        module: Host,
        seer: Seer,
        look: LookValues,
        *,
        camera: str = "wrist",
        robot: str = "horibot",
    ) -> None:
        self.module = module
        self.seer = seer
        self.look = look
        self.camera_name = camera
        self.robot = robot
        self.settle = Settle(look.settle * 1000, look.settle_deg)
        self.asked = 0
        self._exposure: float | None = None
        self._queue: queue.Queue[zenoh.Query | None] = queue.Queue()
        self._declared: list[zenoh.Subscriber[None] | zenoh.Queryable[None]] = []
        self._worker: threading.Thread | None = None
        self._calibration: Calibration | None = None
        self._camera: Camera | None = None

    def __enter__(self) -> Self:
        session = self.module.session
        self._calibration = Calibration(
            session, sender=self.module.name, robot=self.robot, cameras=[self.camera_name]
        )
        self._camera = Camera(session, self.camera_name, sender=self.module.name)
        state_key = bus.KEYS["state"].replace("{robot}", self.robot)
        self._declared = [
            session.declare_subscriber(state_key, self._on_state),
            session.declare_queryable(keys.perception(self.module.app), self._queue.put),
        ]
        self._worker = threading.Thread(target=self._work, name="perception", daemon=True)
        self._worker.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for declared in self._declared:
            declared.undeclare()
        self._declared = []
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(STOP_S)
        if self._calibration is not None:
            self._calibration.close()

    def _on_state(self, sample: zenoh.Sample) -> None:
        try:
            message = bus.RobotStateMsg.model_validate_json(sample.payload.to_bytes())
        except ValidationError:
            return
        controller = message.body.controller
        if controller is not None:
            self.settle.push(float(message.t), controller.q_deg)

    def _work(self) -> None:
        while (query := self._queue.get()) is not None:
            try:
                payload = query.payload
                if payload is None:
                    raise ValueError("물음에 내용이 없다")
                seen = self.see(Look.model_validate_json(payload.to_bytes()))
            except NOT_SEEN as error:
                query.reply_err(f"{type(error).__name__}: {error}")
            else:
                query.reply(query.key_expr, seen.model_dump_json(exclude_none=True))
            finally:
                query.drop()

    def see(self, look: Look) -> Seen:
        """보라 하나: 노출 → 가라앉기 → 버티기 → 책상 관측 → 셈."""
        assert self._camera is not None and self._calibration is not None, "with 문 안에서 부른다"
        near = look.what in ("near", "placed")
        exposure_us = self.look.near_exposure_us if near else self.look.far_exposure_us
        if self._exposure != exposure_us:
            fixed = bus.ExposureFixed(exposure_us=exposure_us, gain=self.look.gain)
            self._camera.control(exposure=fixed)
            self._exposure = exposure_us
        start = self.settle.wait(self.look.settle_timeout)
        self.asked += 1
        tag = f"{self.module.name}-{self.asked}-{look.what}"
        live = bus_hold(
            self._camera,
            self._calibration,
            after_ms=start + exposure_us / 2000 + AFTER_MS,
            count=self.look.near_frames if near else self.look.frames,
            tag=tag,
            exposure=bus.ExposureValue(exposure_us=exposure_us, gain=self.look.gain),
        )
        observe_plane(self._calibration, live, tag=tag)
        if live.fix.too_large:
            return Seen(
                t_ms=live.hold.t_ms,
                camera=Pose.from_matrix(live.hold.T_cam),
                warnings=["camera_fix"],
                model=self.seer.model,
                frames=list(live.hold.frames),
            )
        return self.seer.see(look, live.hold)
