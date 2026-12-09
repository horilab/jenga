"""인식 시험의 가짜 버스 세상 (horibot 0053·0054): 시험 라우터에 로봇 정보·상태, 값 묶음, 손목 카메라 모듈(장 묻기와
노출 조작)을 낸다.

장면: 카메라가 책상 위 0.25 m에서 곧게 내려다본다. 팔은 카메라가 `arm_m` 높이에 있다고 셈한다 (기본 5 mm 높다).
"""

import json
import threading
import time

import numpy as np
import zenoh
from horibot_bus import bus
from horibot_bus.calibration import matrix_pose
from horibot_bus.camera import pack

W, H = 160, 120
MODE = "160x120@5+ir"
TABLE_M = 0.25
ARM_M = 0.255
PAIR = {"calibration_hash": "72b4e792", "kinematics_hash": "24275a87"}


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


def envelope(kind: str, body: object, seq: int = 0, request: int | None = None) -> str:
    message: dict[str, object] = {
        "sender": "test",
        "seq": seq,
        "t": int(time.time() * 1000),
        "type": kind,
        "body": body,
    }
    if request is not None:
        message["id"] = request
    return json.dumps(message)


class FakeWorld:
    """로봇 정보·상태와 손목 카메라 모듈 자리. 상태의 관절 각은 `q_deg`이고 시험이 바꿀 수 있다."""

    def __init__(
        self, session: zenoh.Session, *, left_format: str = "uyvy", arm_m: float = ARM_M
    ) -> None:
        self.session = session
        self.left_format = left_format
        self.arm_m = arm_m
        self.q_deg = [-30.0, 17.0, 116.0, 327.0, -123.0, 0.1]
        self.asked: list[dict] = []
        """장 묻기의 몸"""
        self.controls: list[dict] = []
        """노출 조작의 몸"""
        self.last_state_ms = time.time() * 1000
        """마지막으로 낸 로봇 상태의 버스 시각: 장의 찍은 때를 이것에 맞춘다 (시험이 몰려 상태가 늦게 나가도 그 장의 상태가
        캘리브레이션 도우미에 있게)"""
        self._stop = threading.Event()
        self._declared = [
            session.declare_queryable("camera/wrist/frames", self._on_frames),
            session.declare_queryable("camera/wrist/control", self._on_control),
            session.declare_queryable("robot/horibot/info", self._on_info),
            # 캘리브레이션 모듈 자리: 값 묶음을 물으면 답한다
            session.declare_queryable("calibration/wrist/values", self._on_values),
        ]
        self._thread = threading.Thread(target=self._states, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2)
        for declared in self._declared:
            declared.undeclare()

    def _on_values(self, query: zenoh.Query) -> None:
        body = values().model_dump(mode="json", exclude_none=True)
        query.reply("calibration/wrist/values", envelope("camera_values", body))
        query.drop()

    def _on_control(self, query: zenoh.Query) -> None:
        assert query.payload is not None
        request = json.loads(query.payload.to_bytes())
        self.controls.append(request["body"])
        reply = envelope("camera_reply", {"code": "ok"}, request=request["id"])
        query.reply("camera/wrist/control", reply)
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
        link5 = matrix_pose(down_pose(self.arm_m)).model_dump(mode="json")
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
                    "q_deg": list(self.q_deg),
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
            message = envelope("state", state, seq)
            self.session.put("robot/horibot/state", message)
            self.last_state_ms = json.loads(message)["t"]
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
        captured = self.last_state_ms  # 마지막 상태의 때에 찍었다 (찍은 뒤에 답한다)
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
                    "captured_ms": captured,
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
