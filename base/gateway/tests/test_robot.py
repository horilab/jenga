"""흉내 로봇 (0005의 7의 차례 1): 컨트롤러처럼 건 지 1초가 지난 잠금만 풀고, 정지는 섰다고 보인다."""

import threading

from horilab_gateway import UNLOCK_AFTER_MS, DemoRobot, RobotView


class Clock:
    def __init__(self) -> None:
        self.ms = 5_000

    def __call__(self) -> int:
        return self.ms


def test_it_starts_locked_and_unlocks_only_a_lock_older_than_a_second() -> None:
    clock = Clock()
    robot = DemoRobot(now_ms=clock, relock_s=None)
    seen: list[RobotView] = []
    robot.watch(seen.append)
    lock = robot.view().lock
    assert lock is not None
    assert (lock.reason, lock.since_ms) == ("블록 채우기", 5_000)

    clock.ms += UNLOCK_AFTER_MS - 1
    robot.confirm("시험 화면 (폰)")
    assert robot.view().lock == lock  # 컨트롤러처럼 받지 않는다
    assert seen == []

    clock.ms += 1
    robot.confirm("시험 화면 (폰)")
    assert robot.view().lock is None
    assert robot.confirms == ["시험 화면 (폰)", "시험 화면 (폰)"]
    assert [v.lock for v in seen] == [None]


def test_it_locks_again_with_the_next_reason() -> None:
    clock = Clock()
    robot = DemoRobot(now_ms=clock, relock_s=0.01)
    locked = threading.Event()
    robot.watch(lambda v: locked.set() if v.lock is not None else None)
    clock.ms += UNLOCK_AFTER_MS
    robot.confirm("시험")
    assert locked.wait(2)
    lock = robot.view().lock
    assert lock is not None
    assert lock.reason == "사람 차례"
    robot.close()


def test_a_stop_shows_the_robot_stopped_until_the_next_lock() -> None:
    robot = DemoRobot(now_ms=Clock(), relock_s=None)
    robot.stop("시험 화면 (PC)")
    view = robot.view()
    assert view.stopped == "정지 (시험 화면 (PC))"
    assert view.control is None
    assert robot.stops == ["시험 화면 (PC)"]
    robot.lock("사람 차례")
    assert robot.view().stopped is None
