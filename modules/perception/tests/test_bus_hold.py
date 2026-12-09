"""버스로 받는 버티기 (hold.bus_hold, 0006의 2의 1, horibot 0053·0054): 시험 라우터에 가짜 카메라 모듈, 로봇 상태,
값 묶음을 내고, 장을 받아 책상 평면으로 카메라 자리를 고치고 책상 관측을 내는지 본다.

장면은 `fake_world`다: 카메라가 책상 위 0.25 m에서 곧게 내려다보고, 팔은 카메라가 5 mm 높다(0.255 m)고 셈한다.
"""

import time
from collections.abc import Iterator

import cv2
import numpy as np
import pytest
import zenoh
from horibot_bus import bus
from horibot_bus.calibration import Calibration
from horibot_bus.camera import Camera
from modules.perception.tests.fake_world import ARM_M, TABLE_M, FakeWorld, H, W

from horilab_runtime import free_endpoint, open_router, open_session
from jenga_perception.hold import HoldError, bus_hold, observe_plane


@pytest.fixture
def client() -> Iterator[zenoh.Session]:
    endpoint = free_endpoint()
    router = open_router(endpoint)
    try:
        with open_session(endpoint) as session:
            yield session
    finally:
        router.close()


def test_bus_hold_fixes_the_camera_with_the_table_and_observes_it(client: zenoh.Session) -> None:
    world = FakeWorld(client)
    observed: list[bus.ObservationMsg] = []
    sub = client.declare_subscriber(
        "calibration/wrist/observe",
        lambda s: observed.append(bus.ObservationMsg.model_validate_json(s.payload.to_bytes())),
    )
    try:
        time.sleep(0.3)
        calibration = Calibration(client, sender="test-perception", cameras=["wrist"])
        time.sleep(0.5)  # 모듈은 뜰 때 만들어 두므로 버티기 때는 상태가 쌓여 있다
        camera = Camera(client, "wrist", sender="test-perception")
        live = bus_hold(
            camera,
            calibration,
            after_ms=time.time() * 1000,
            count=3,
            tag="s1-pick-9",
            exposure=bus.ExposureSettled(kind="settled"),
        )
        asked = world.asked[-1]
        assert asked["streams"] == ["depth", "left"] and asked["tag"] == "s1-pick-9"
        hold = live.hold
        assert len(hold.images) == 3 and hold.images[0].shape == (H, W, 3)
        uyvy = np.full((H, W, 2), 128, dtype=np.uint8)
        uyvy[:, :, 1] = 90
        expected = cv2.cvtColor(uyvy, cv2.COLOR_YUV2BGR_UYVY)  # 카메라 모듈의 무손실 기록과 같은 셈
        assert hold.images[0].dtype == np.uint8 and np.array_equal(hold.images[0], expected)
        assert np.allclose(hold.depths[0], TABLE_M, atol=1e-6)
        assert hold.K[0, 0] == 100.0 and hold.frames == ("40", "41", "42")
        assert live.arm.camera[2, 3] == pytest.approx(ARM_M, abs=1e-6), "팔이 셈한 자리"
        assert live.fix.dz_mm == pytest.approx(-5.0, abs=0.05), "책상 평면이 5 mm 낮게 고친다"
        assert live.fix.tilt_total_deg == pytest.approx(0.0, abs=0.05)
        assert hold.T_cam[2, 3] == pytest.approx(TABLE_M, abs=1e-4) and not live.fix.too_large
        observe_plane(calibration, live, tag="s1-pick-9", span=1)
        deadline = time.monotonic() + 2
        while not observed and time.monotonic() < deadline:
            time.sleep(0.02)
        body = observed[0].body
        assert body.tag == "s1-pick-9" and body.frame == 41 and body.values == "0000abcd"
        assert isinstance(body.seen, bus.SeenPlane) and body.seen.distance_mm == pytest.approx(
            250.0, abs=0.1
        )
        calibration.close()
    finally:
        sub.undeclare()
        world.close()


def test_a_hold_without_the_left_eye_is_refused(client: zenoh.Session) -> None:
    world = FakeWorld(client, left_format="yuyv")
    try:
        time.sleep(0.3)
        calibration = Calibration(client, sender="test-perception", cameras=["wrist"])
        with pytest.raises(HoldError, match="UYVY"):
            bus_hold(
                Camera(client, "wrist", sender="t"),
                calibration,
                after_ms=time.time() * 1000,
                count=1,
                tag="x",
            )
        calibration.close()
    finally:
        world.close()
