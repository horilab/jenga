"""톡 기록: 글로 남겼다 다시 읽으면 같다."""

from horilab_msgs import Pose
from jenga_msgs import BlockMove, SceneState, TapRecord, TapStep


def test_a_tap_record_round_trips() -> None:
    pushed = BlockMove(block=3, u_mm=1.41, v_mm=0.02, spread_mm=0.08, pixels=900)
    record = TapRecord(
        n=1,
        block=3,
        sign=1,
        method="gripper",
        command_mm=1.5,
        gap_mm=6.0,
        finger_mm=7.5,
        camera=Pose(xyz_mm=[100.0, 50.0, 180.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0]),
        still=True,
        t_before=1000,
        steps=[
            TapStep(finger_mm=6.0, blocked=False, t_ms=2000, moves=[]),
            TapStep(finger_mm=7.5, blocked=False, t_ms=2500, moves=[pushed]),
        ],
        t_after=4000,
        after=[BlockMove(block=7, u_mm=0.12, v_mm=-0.01, spread_mm=0.05, pixels=600)],
        scene=SceneState(t_ms=900, blocks=[]),
    )
    assert TapRecord.model_validate_json(record.model_dump_json()) == record
