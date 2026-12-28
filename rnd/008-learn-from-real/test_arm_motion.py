"""`arm_motion.py`: 가르친 팔 모형이 빼 둔 판에서 맞힌 정도를 한 줄로 낸다 (판 뒤 한 줄이 판마다 찍는다)."""

import argparse
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arm_motion  # noqa: E402


def test_said_tells_how_the_model_did_on_the_run_it_never_saw(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "arm-2026-12-27_22-48-10"
    folder.mkdir()
    note = {
        "params": {
            "hold": "2026-12-27_22-48-10_real-push-tower",
            "games": 17,
            "learn_minutes": 127.1,
            "held_minutes": 44.8,
            "ahead": 150,
        },
        "metrics": {
            "held_hit": 0.9312,
            "held_hit_if_always_still": 0.8801,
            "held_hit_if_repeat_last": 0.8904,
            "held_hit_when_moved": 0.5923,
            "held_hit_when_moved_if_repeat_last": 0.4102,
            "roll_drift_ticks_at_end": 1.5234,
        },
    }
    (folder / "motion.json").write_text(json.dumps(note), encoding="utf-8")

    arm_motion.said(argparse.Namespace(model=str(folder)))

    line = capsys.readouterr().out.strip()
    assert "\n" not in line
    assert line.startswith(
        "arm-2026-12-27_22-48-10: 배운 판 16개(127.1분), 빼 둔 판 2026-12-27_22-48-10_real-push-tower(44.8분)"
    )
    # 맞힌 몫은 그냥 두지 않고, 아무것도 배우지 않은 두 가지(늘 안 돈다, 앞 줄을 되풀이)와 나란히 낸다
    assert "맞힌 몫 0.931 (늘 안 돈다고 하면 0.880, 앞 줄을 되풀이하면 0.890)" in line
    assert "실제로 돈 줄만 0.592 (앞 줄을 되풀이하면 0.410)" in line
    assert "1.5초를 혼자 굴린 끝의 차 1.52칸" in line
