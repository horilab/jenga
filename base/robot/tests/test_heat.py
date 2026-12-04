"""열 거르기: 일 하나를 해도 알림 기준 아래면 그대로, 아니면 쉬러 가서 식힌 뒤 일어나 갈 곳에 간다."""

import pytest

from horilab_msgs import run
from horilab_robot import HeatGate, Named, Rest, Wake, heat_gate
from horilab_robot.fake import FakeRobot

GATE = HeatGate(delta_c=2.0, cool_margin_c=3.0, check_s=60.0)
READY = Named(name="jenga/대기")


def test_passes_when_a_job_stays_under_the_warning() -> None:
    robot = FakeRobot(temp_c=42.9)
    assert run(heat_gate(GATE, READY), robot.answer) is False
    assert not any(isinstance(q, Rest) for q in robot.log)


def test_rests_until_cool_then_wakes_and_goes_to_ready() -> None:
    robot = FakeRobot(temp_c=43.1, cool_per_s_c=0.005)  # 0.3 °C/분 (0002의 배경)
    assert run(heat_gate(GATE, READY), robot.answer) is True
    kinds = [type(q) for q in robot.log]
    assert kinds.index(Rest) < kinds.index(Wake)
    assert robot.log[-1] == Wake(to=READY)  # 갈 곳을 늘 준다: 없으면 홈 자세로 갈 수 있다
    assert max(robot.temp_c) + GATE.delta_c + GATE.cool_margin_c < robot.temp_warn_c
    assert robot.at == "jenga/대기"
    assert robot.time_s == pytest.approx(60.0 * 11)  # 43.1 → 39.8 °C: 1분에 0.3 °C씩 11번


def test_does_not_rest_while_holding() -> None:
    robot = FakeRobot(temp_c=44.0)
    robot.holding = True
    with pytest.raises(RuntimeError, match="쥔 것"):
        run(heat_gate(GATE, READY), robot.answer)


def test_refuses_when_no_temperature_was_read() -> None:
    robot = FakeRobot()
    robot.temp_c = [None] * 7  # type: ignore
    with pytest.raises(RuntimeError, match="온도"):
        run(heat_gate(GATE, READY), robot.answer)
