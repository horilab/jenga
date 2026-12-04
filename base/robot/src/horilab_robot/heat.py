"""열 거르기 (jenga 0002의 3): 일 하나를 하기 전에 "가장 뜨거운 서보 + δ < 알림 기준"인지 본다. 아니면 쉬러 가서
토크를 끄고 식힌 뒤 일어난다. 과열 보호 정지(쉬는 기준)에 닿기 전에 미리 쉬려는 것이다.

일의 단위와 δ는 응용이 정한다 (젠가는 쌓기의 블록마다, 로봇 차례마다, 솜씨마다). 쥔 것이 있을 때는 거르지 않는다:
쉬러 가기 전에 내려놓을 곳을 응용이 정해야 해서다.
"""

from dataclasses import dataclass

from horilab_msgs import Steps, Wait, Waited, ask
from horilab_robot.asks import Done, Goal, ReadState, Rest, RobotState, Wake


@dataclass(frozen=True)
class HeatGate:
    """열 거르기의 값 [°C, s]."""

    delta_c: float
    """일 하나를 하는 동안 오를 온도의 어림"""
    cool_margin_c: float
    """쉬고 나서는 가장 뜨거운 서보 + δ + 이 값이 알림 기준보다 낮아질 때까지 식힌다"""
    check_s: float
    """식히는 동안 온도를 보는 간격"""

    def ok(self, state: RobotState) -> bool:
        """일 하나를 해도 알림 기준에 닿지 않는다."""
        return hottest(state) + self.delta_c < state.temp_warn_c

    def cooled(self, state: RobotState) -> bool:
        """쉬고 나서 다시 일해도 된다."""
        return hottest(state) + self.delta_c + self.cool_margin_c < state.temp_warn_c


def hottest(state: RobotState) -> float:
    """가장 뜨거운 서보의 온도 [°C]."""
    read = [t for t in state.temp_c if t is not None]
    if not read:
        raise RuntimeError("서보 온도를 하나도 읽지 못했다")
    return max(read)


def heat_gate(gate: HeatGate, ready: Goal) -> Steps[bool]:
    """열을 거른다. 쉬고 왔으면 참이다: 그때 팔은 일어나서 ready에 가 있다. 일어날 때 갈 곳을 늘 준다: 주지 않으면
    로봇의 준비 자세나 홈 자세로 가는데, 응용이 둔 물체가 홈 자세 둘레에 있을 수 있다 (젠가 탑)."""
    state = yield from ask(ReadState(), RobotState)
    if state.holding:
        raise RuntimeError("쥔 것이 있을 때는 열을 거르지 않는다")
    if gate.ok(state):
        return False
    yield from ask(Rest(), Done)
    while not gate.cooled(state):
        yield from ask(Wait(seconds=gate.check_s), Waited)
        state = yield from ask(ReadState(), RobotState)
    yield from ask(Wake(to=ready), Done)
    return True
