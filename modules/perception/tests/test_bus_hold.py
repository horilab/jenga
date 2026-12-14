"""버스로 받는 버티기 (hold.bus_hold, 0006의 2의 1, horibot 0053·0054): 시험 라우터에 가짜 카메라 모듈, 로봇 상태,
값 묶음을 내고, 장을 받아 책상 평면으로 카메라 자리를 고치고 책상 관측을 내는지 본다.

장면: 카메라가 책상 위 0.25 m에서 곧게 내려다본다. 팔은 카메라가 5 mm 높다(0.255 m)고 셈한다.
"""

import json
import threading
import time
from collections.abc import Iterator

import cv2
import numpy as np
import pytest
import zenoh
from horibot_bus import bus
from horibot_bus.calibration import Calibration, matrix_pose
from horibot_bus.camera import Camera, pack

from horilab_runtime import free_endpoint, open_router, open_session
from jenga_perception.change import bus_shots
from jenga_perception.hold import HoldError, bus_hold, observe_plane
from jenga_perception.settle import bus_state_watch

W, H = 160, 120
MODE = "160x120@5+ir"
TABLE_M = 0.25
ARM_M = 0.255
PAIR = {"calibration_hash": "72b4e792", "kinematics_hash": "24275a87"}


@pytest.fixture
def client() -> Iterator[zenoh.Session]:
    endpoint = free_endpoint()
    router = open_router(endpoint)
    try:
        with open_session(endpoint) as session:
            yield session
    finally:
        router.close()


def down_pose(z: float) -> np.ndarray:
    """곧게 내려다보는 카메라 (카메라 x = 셀 x, y = 셀 −y, z = 셀 −z), 셀 (0.2, −0.1, z)."""
    T = np.eye(4)
    T[:3, :3] = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    T[:3, 3] = [0.2, -0.1, z]
    return T


def values() -> bus.CameraValues:
    lens = bus.LensValues(fx=100.0, fy=100.0, cx=80.0, cy=60.0, model="none", coeffs=[0.0] * 5)
    return bus.CameraValues(
        camera="wrist",
        fingerprint="0000abcd",
        usable=True,
        mount="robot/horibot/link5",
        hand_eye=matrix_pose(np.eye(4)),
        hand_eye_std_mm=[0.7, 0.7, 0.7],
        hand_eye_std_deg=[0.1, 0.4, 0.1],
        lenses=[
            bus.ModeLens(mode=MODE, stream=s, width=W, height=H, lens=lens, factory=True)
            for s in ("depth", "left")
        ],
        pair=bus.ValuesPair(**PAIR),
        source=bus.ValuesSource(note="시험", date="2026-12-08"),
    )


def envelope(kind: str, body: object, seq: int = 0) -> str:
    return json.dumps(
        {"sender": "test", "seq": seq, "t": int(time.time() * 1000), "type": kind, "body": body}
    )


class FakeWorld:
    """로봇 정보·상태와 손목 카메라 모듈 자리."""

    def __init__(self, session: zenoh.Session, *, left_format: str = "uyvy") -> None:
        self.session = session
        self.left_format = left_format
        self.asked: list[dict] = []
        self._stop = threading.Event()
        self._queryable = session.declare_queryable("camera/wrist/frames", self._on_frames)
        self._info = session.declare_queryable("robot/horibot/info", self._on_info)
        # 캘리브레이션 모듈 자리: 값 묶음을 물으면 답한다
        self._values = session.declare_queryable("calibration/wrist/values", self._on_values)
        self._thread = threading.Thread(target=self._states, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2)
        self._queryable.undeclare()
        self._info.undeclare()
        self._values.undeclare()

    def _on_values(self, query: zenoh.Query) -> None:
        body = values().model_dump(mode="json", exclude_none=True)
        query.reply("calibration/wrist/values", envelope("camera_values", body))
        query.drop()

    def _on_info(self, query: zenoh.Query) -> None:
        body = {
            "robot": "horibot",
            "api_version": bus.API_VERSION,
            "schema_hash": bus.SCHEMA_HASH,
            "module": "test",
            "connected": True,
            "controller": {
                "controller": "test",
                "backend": "real",
                "base": {"xyz_mm": [0, 0, 0], "quat_xyzw": [0, 0, 0, 1]},
                "kinematics_hash": PAIR["kinematics_hash"],
                "collision_hash": "a",
                "installation_hash": "b",
                "calibration_hash": PAIR["calibration_hash"],
                "tool": "평행 그리퍼",
                "poses": ["rest"],
                "temp_warn_c": 42.0,
                "temp_rest_c": 45.0,
            },
        }
        query.reply("robot/horibot/info", envelope("info", body))
        query.drop()

    def _states(self) -> None:
        link5 = matrix_pose(down_pose(ARM_M)).model_dump(mode="json")
        seq = 0
        while not self._stop.wait(0.01):
            state = {
                "connected": True,
                "controller": {
                    "phase": "off",
                    "safety": "normal",
                    "motion": "still",
                    "mode": "auto",
                    "speed_percent": 100.0,
                    "queued": 0,
                    "q_deg": [-30.0, 17.0, 116.0, 327.0, -123.0, 0.1],
                    "load_percent": [0.0] * 6,
                    "temp_c": [30] * 6,
                    "voltage_v": [12.0] * 6,
                    "servo_errors": [0] * 6,
                    "heat": {"state": "normal", "hottest": 2},
                    "links": [link5] * 6,
                    "jog": {
                        "kind": "joint",
                        "frame": "base",
                        "mode": "move",
                        "speed": "slow",
                        "step": "small",
                    },
                    "tool": "평행 그리퍼",
                    "kinematics_hash": PAIR["kinematics_hash"],
                    "records": {
                        "recording": False,
                        "free_gb": 40.0,
                        "clock_synced": True,
                        "upload": {"unsent": 0},
                    },
                    "notices": [],
                },
                "scene": "0",
            }
            self.session.put("robot/horibot/state", envelope("state", state, seq))
            seq += 1

    def _on_frames(self, query: zenoh.Query) -> None:
        assert query.payload is not None
        request = json.loads(query.payload.to_bytes())
        self.asked.append(request["body"])
        depth = np.full((H, W), round(TABLE_M / 1e-4), dtype="<u2")
        if self.left_format == "uyvy":
            left = np.full((H, W, 2), 128, dtype=np.uint8)
            left[:, :, 1] = 90
        else:
            left = np.full((H, W, 3), 90, dtype=np.uint8)
        now = time.time() * 1000
        for index in range(request["body"]["count"]):
            for stream, data, fmt in (
                ("depth", depth.tobytes(), "z16"),
                ("left", left.tobytes(), self.left_format),
            ):
                head = {
                    "frame": 40 + index,
                    "index": index,
                    "stream": stream,
                    "format": fmt,
                    "width": W,
                    "height": H,
                    "bytes": len(data),
                    "captured_ms": now - 300 + 100 * index,  # 찍은 뒤에 답한다
                    "mode": MODE,
                    "tag": request["body"].get("tag"),
                }
                if stream == "depth":
                    head["depth_scale_m"] = 1e-4
                message = {
                    "sender": "camera-module/wrist",
                    "id": request["id"],
                    "seq": index,
                    "t": int(now),
                    "type": "plane",
                    "body": head,
                }
                query.reply("camera/wrist/frames", pack(json.dumps(message), data))
        query.drop()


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


def test_step_shots_ask_after_the_arm_settled(client: zenoh.Session) -> None:
    """보며 밀기의 걸음 장도 가라앉은 창 뒤의 장을 묻는다 (horibot 0053의 3, 갈래 001 12-15)."""
    world = FakeWorld(client)
    try:
        time.sleep(0.3)
        calibration = Calibration(client, sender="test-perception", cameras=["wrist"])
        time.sleep(0.5)
        take = bus_shots(Camera(client, "wrist", sender="t"), calibration, settle=lambda: 1234.0)
        take(2, "step")
        assert world.asked[-1]["after_ms"] == 1234.0
        calibration.close()
    finally:
        world.close()


def test_state_watch_follows_the_robot_state_on_the_bus(client: zenoh.Session) -> None:
    world = FakeWorld(client)
    watch, subscriber = bus_state_watch(client, "horibot")
    try:
        time.sleep(0.6)  # 선 상태가 0.3 s 넘게 쌓인다
        after = watch.settled_after(wait_ms=1000)
        assert after is not None and abs(after - time.time() * 1000) < 200, "벌써 서 있으면 물은 때"
    finally:
        subscriber.undeclare()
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
