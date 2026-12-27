"""조립한 돌림판을 서보로 처음 돌려 본다 (갈래 006, 통과 기준 3의 앞 걸음). 탑 없이 판과 검정 상판만 단 채로 한다.

hori3의 ~/turntable에서 돌린다 (따로 까는 것 없음):
  RUN="$HOME/.local/bin/uv run --no-project --exclude-newer 2026-12-06 --with dynamixel-sdk python -I"
  $RUN first_turn.py read       # 읽기만 한다. 움직이지 않는다
  $RUN first_turn.py turn       # 돌린다. 사용자가 곁에서 "시작"이라고 한 뒤에만
  python3 -I first_turn.py selftest   # 서보 없이 흉내로 멈춤 규칙과 걸린 자리 찾기를 본다

turn: 5도 움직여 보기 → 한쪽으로 한 바퀴 → 되돌아 한 바퀴 → 90도씩 넷(약 2초씩). 도는 동안 전류와 자리를 읽어,
전류가 튀는 각도(선이나 판이 쓸리는 자리)를 찾는다. 견줄 값은 12-13의 맨 서보: 7.6 rpm에서 평균 15, 가장 큰 값 26 mA.

멈춤: 전류가 STOP_MA를 STOP_S 동안 넘거나, 가야 할 자리에서 LAG_DEG 넘게 처지거나, STUCK_S 동안 안 움직이면 바로 토크를
끈다. 연결이 끊기면 서보가 스스로 멈춘다 (Bus Watchdog). 어떻게 끝나든 토크를 끈다. 기록은 ~/turntable/runs/에 CSV로 남긴다.

이득 (12-23 실물, tune.py): 서보에 있던 값(P 250)은 처짐 4도에 50 mA밖에 안 내어 조금 뻑뻑한 자리(240~250도)에서 못
넘어갔다. P 1200은 넘어가지만 탑과 같이 1초에 8번 떤다(전류 ±22 mA). P 600, D 300이 떨지 않고 넘어간다(±4 mA).
"""

from __future__ import annotations

import importlib
import math
import signal
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

PORT, BAUD, ID = "/dev/ttyACM0", 57600, 1
TICKS = 4096  # 한 바퀴의 자리 값
GOAL_MA = 200  # 낼 수 있는 전류의 위 끝 (서보 한계 400 mA, OpenRB의 USB 퓨즈 500 mA 아래)
STOP_MA, STOP_S = 150, 0.2  # 이보다 세게 이만큼 이어지면 걸린 것으로 보고 끈다
LAG_DEG = 8.0  # 가야 할 자리와 이만큼 벌어지면 끈다
STUCK_S, STUCK_DEG = 1.2, 1.0  # 가야 할 자리와 STUCK_DEG 넘게 떨어진 채 이만큼 안 움직이면 끈다
GAINS = (600, 300)  # 위치 제어의 P, D (12-23 실물에서 고름)
SLOW = (2, 15)  # 가속·속도 프로파일: 약 3.4 rpm (한 바퀴 18초쯤)
QUARTER = (4, 66)  # 90도를 2초쯤에 (통과 기준 3의 빠르기)
NEAR_TICKS = (
    3  # 서보가 내는 길의 끝은 목표와 눈금 하나쯤 다를 수 있다 (12-27 실물: 목표 9249, 길의 끝 9250)
)
BIN = 10  # 전류를 모아 볼 각도 칸 [도]

# XL330-M288 표 (Protocol 2.0): 주소, 바이트
MODE, CURRENT_LIMIT, TORQUE, HW_ERROR, WATCHDOG = (11, 1), (38, 2), (64, 1), (70, 1), (98, 1)
GOAL_CURRENT, ACCEL, VELOCITY, GOAL = (102, 2), (108, 4), (112, 4), (116, 4)
D_GAIN, P_GAIN = (80, 2), (84, 2)
MOVING, CURRENT, POSITION, TRAJECTORY = (122, 1), (126, 2), (132, 4), (140, 4)
VOLTAGE, TEMPERATURE = (144, 2), (146, 1)
Reg = tuple[int, int]


class Bus(Protocol):
    def read(self, reg: Reg) -> int: ...
    def write(self, reg: Reg, value: int) -> None: ...
    def now(self) -> float: ...
    def wait(self, seconds: float) -> None: ...


def signed(value: int, size: int) -> int:
    top = 1 << (8 * size)
    return value - top if value >= top // 2 else value


class Dynamixel:
    """OpenRB-150 너머의 XL330 하나."""

    def __init__(self) -> None:
        sdk: Any = importlib.import_module("dynamixel_sdk")
        self.port = sdk.PortHandler(PORT)
        try:
            opened = self.port.openPort() and self.port.setBaudRate(BAUD)
        except OSError:  # 보드가 안 꽂혔거나 꺼져 있으면 장치 파일이 없다
            opened = False
        if not opened:
            raise SystemExit(f"{PORT}를 못 열었다 (USB-C 선과 보드의 초록 불을 본다)")
        self.packet = sdk.PacketHandler(2.0)

    def read(self, reg: Reg) -> int:
        addr, size = reg
        fn = {1: "read1ByteTxRx", 2: "read2ByteTxRx", 4: "read4ByteTxRx"}[size]
        for _ in range(3):
            value, result, _error = getattr(self.packet, fn)(self.port, ID, addr)
            if result == 0:
                return signed(value, size)
        raise RuntimeError(f"서보가 대답하지 않는다 (주소 {addr})")

    def write(self, reg: Reg, value: int) -> None:
        addr, size = reg
        fn = {1: "write1ByteTxRx", 2: "write2ByteTxRx", 4: "write4ByteTxRx"}[size]
        raw = value & ((1 << (8 * size)) - 1)
        result, error = getattr(self.packet, fn)(self.port, ID, addr, raw)
        if result != 0 or error != 0:
            raise RuntimeError(f"쓰기가 안 됐다 (주소 {addr}, 결과 {result}, 오류 {error})")

    def now(self) -> float:
        return time.monotonic()

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)


class Stopped(Exception):
    """멈춤 규칙에 걸렸다."""


@dataclass
class Turntable:
    bus: Bus
    rows: list[tuple[str, float, float, float, int]] = field(default_factory=list)
    home: int = 0

    def deg(self, ticks: int) -> float:
        return (ticks - self.home) * 360 / TICKS

    def start(self) -> None:
        b = self.bus
        b.write(TORQUE, 0)
        b.write(WATCHDOG, 0)  # 앞에서 걸린 멈춤을 푼다
        b.write(CURRENT_LIMIT, 400)
        b.write(MODE, 5)  # 전류를 묶은 위치 제어
        b.write(GOAL_CURRENT, GOAL_MA)
        b.write(P_GAIN, GAINS[0])
        b.write(D_GAIN, GAINS[1])
        self.home = b.read(POSITION)
        b.write(GOAL, self.home)
        b.write(TORQUE, 1)
        b.write(WATCHDOG, 15)  # 0.3초 동안 말이 없으면 서보가 스스로 멈춘다

    def stop(self) -> None:
        # 끄는 도중에 온 신호(timeout은 두 번 보낸다)가 끄기를 끊지 못하게 한다 (12-23: 토크가 켜진 채 남았다)
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
            signal.signal(sig, signal.SIG_IGN)
        for reg, value in ((TORQUE, 0), (WATCHDOG, 0)):
            for _ in range(5):
                try:
                    self.bus.write(reg, value)
                    break
                except RuntimeError:
                    self.bus.wait(0.05)

    def go(self, name: str, to_deg: float, profile: tuple[int, int]) -> float:
        """to_deg(처음 자리에서 잰 각)까지 간다. 선 뒤의 어긋남 [도]을 낸다."""
        b = self.bus
        b.write(ACCEL, profile[0])
        b.write(VELOCITY, profile[1])
        goal = self.home + round(to_deg * TICKS / 360)
        b.write(GOAL, goal)
        t0, high = b.now(), None
        still, moved = 0, (0.0, b.read(POSITION))
        while True:
            t = b.now() - t0
            current, pos, want = b.read(CURRENT), b.read(POSITION), b.read(TRAJECTORY)
            self.rows.append((name, t, self.deg(pos), self.deg(want), current))
            high = (high if high is not None else t) if abs(current) >= STOP_MA else None
            if high is not None and t - high >= STOP_S:
                raise Stopped(f"{name}: {self.deg(pos):.0f}도에서 전류 {abs(current)} mA가 이어짐")
            if abs(pos - want) * 360 / TICKS > LAG_DEG:
                raise Stopped(f"{name}: {self.deg(pos):.0f}도에서 가야 할 자리보다 처짐")
            if abs(pos - moved[1]) * 360 / TICKS > 0.25:
                moved = (t, pos)
            if t - moved[0] > STUCK_S and abs(pos - want) * 360 / TICKS > STUCK_DEG:
                raise Stopped(
                    f"{name}: {self.deg(pos):.0f}도에서 {abs(current)} mA로 밀어도 안 움직임"
                )
            there = abs(want - goal) <= NEAR_TICKS
            still = still + 1 if there and b.read(MOVING) == 0 else 0
            if still >= 10:
                return self.deg(pos) - self.deg(goal)
            if t > 60:
                raise Stopped(f"{name}: 60초 안에 끝나지 않음")
            b.wait(0.01)


def current_by_angle(rows: list[tuple[str, float, float, float, int]]) -> dict[int, float]:
    """각도 칸(한 바퀴 안)마다 전류 크기의 평균 [mA]. 가속하고 서는 처음과 끝 10도는 뺀다."""
    lo, hi = min(r[2] for r in rows) + 10, max(r[2] for r in rows) - 10
    bins: dict[int, list[int]] = {}
    for _, _, deg, _, current in rows:
        if lo <= deg <= hi:
            bins.setdefault(int(deg % 360 // BIN) * BIN, []).append(abs(current))
    return {k: statistics.fmean(v) for k, v in sorted(bins.items())}


def rubs(profile: dict[int, float]) -> list[int]:
    """둘레보다 전류가 뚜렷이 큰 각도 칸 (쓸리거나 걸리는 자리)."""
    mid = statistics.median(profile.values())
    return [k for k, v in profile.items() if v > 1.5 * mid + 10]


def turn(bus: Bus) -> tuple[Turntable, str]:
    table = Turntable(bus)
    try:
        table.start()
        table.go("움직여 보기", 5, SLOW)
        table.go("한 바퀴", 370, SLOW)
        table.go("되돌아 한 바퀴", 0, SLOW)
        errors = [table.go(f"90도 {k}", 90 * k, QUARTER) for k in (1, 2, 3, 4)]
        end = "끝까지 돌았다. 90도마다 선 자리의 어긋남 " + ", ".join(f"{e:+.2f}" for e in errors)
        return table, end + "도"
    except Stopped as why:
        return table, f"멈춤: {why}. 토크를 껐다"
    finally:
        table.stop()


def report(table: Turntable, end: str) -> None:
    print(end)
    for name in ("한 바퀴", "되돌아 한 바퀴"):
        rows = [r for r in table.rows if r[0] == name]
        if len(rows) < 50 or max(r[2] for r in rows) - min(r[2] for r in rows) < 60:
            continue
        profile = current_by_angle(rows)
        peak = max(abs(r[4]) for r in rows)
        mean = statistics.fmean(profile.values())
        print(
            f"{name}: 전류 평균 {mean:.0f}, 가장 큰 값 {peak} mA (맨 서보 평균 15, 가장 큰 값 26)"
        )
        print("  각도마다:", " ".join(f"{k}:{v:.0f}" for k, v in profile.items()))
        print("  튀는 자리:", ", ".join(f"{k}~{k + BIN}도" for k in rubs(profile)) or "없음")


def save(table: Turntable) -> Path:
    folder = Path.home() / "turntable" / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime("%Y-%m-%d_%H%M%S_first-turn.csv")
    lines = ["move,t_s,deg,want_deg,current_ma"]
    lines += [f"{n},{t:.3f},{d:.2f},{w:.2f},{c}" for n, t, d, w, c in table.rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def show(bus: Bus) -> None:
    print(
        "운전 모드",
        bus.read(MODE),
        "· 전류 한계",
        bus.read(CURRENT_LIMIT),
        "mA · 토크",
        bus.read(TORQUE),
    )
    print("자리", bus.read(POSITION), "· 전류", bus.read(CURRENT), "mA · 오류", bus.read(HW_ERROR))
    print("전압", bus.read(VOLTAGE) / 10, "V · 온도", bus.read(TEMPERATURE), "°C")


class Fake:
    """흉내 서보: 사다리꼴로 가고, 각도마다 마찰 전류가 다르다. jam(도)에서 막힌다. off는 길의 끝이 목표와 다른 눈금이다."""

    def __init__(
        self, rub: tuple[int, int] = (0, 0), jam: float | None = None, off: int = 0
    ) -> None:
        self.regs: dict[Reg, int] = {}
        self.t = 0.0
        self.pos = self.want = 1234.0
        self.speed = 0.0
        self.home = self.pos
        self.rub, self.jam, self.off = rub, jam, off
        self.torque_log: list[int] = []

    def write(self, reg: Reg, value: int) -> None:
        self.regs[reg] = value
        if reg == TORQUE:
            self.torque_log.append(value)

    def read(self, reg: Reg) -> int:
        self._step(0.004)
        deg = (self.pos - self.home) * 360 / TICKS
        if reg == POSITION:
            return round(self.pos)
        if reg == TRAJECTORY:
            return round(self.want)
        if reg == MOVING:
            return int(abs(self.regs.get(GOAL, 0) + self.off - self.pos) > 1)
        if reg == CURRENT:
            blocked = abs(self.want - self.pos) > 5
            if blocked:
                return self.regs[GOAL_CURRENT]
            in_rub = self.rub[0] <= deg % 360 < self.rub[1]
            return round(math.copysign(30 + (60 if in_rub else 0), self.speed)) if self.speed else 0
        return self.regs.get(reg, 0)

    def _step(self, dt: float) -> None:
        self.t += dt
        if not self.regs.get(TORQUE):
            return
        goal = self.regs[GOAL] + self.off
        top = self.regs.get(VELOCITY, 15) * 0.229 / 60 * TICKS
        step = max(-top * dt, min(top * dt, goal - self.want))
        self.speed = step
        self.want += step
        free = self.want
        if self.jam is not None:
            free = min(free, self.home + self.jam * TICKS / 360)
        self.pos = free

    def now(self) -> float:
        return self.t

    def wait(self, seconds: float) -> None:
        self._step(seconds)


def selftest() -> None:
    clean, end = turn(fake := Fake())
    assert end.startswith("끝까지"), end
    assert fake.torque_log[-1] == 0
    one = [r for r in clean.rows if r[0] == "한 바퀴"]
    assert rubs(current_by_angle(one)) == []
    rubbing, end = turn(Fake(rub=(120, 150)))
    assert end.startswith("끝까지"), end
    one = [r for r in rubbing.rows if r[0] == "한 바퀴"]
    assert rubs(current_by_angle(one)) == [120, 130, 140], current_by_angle(one)
    _, end = turn(Fake(off=1))
    assert end.startswith("끝까지"), f"길의 끝이 목표와 한 눈금 다른 서보: {end}"
    _, end = turn(jammed := Fake(jam=200.0))
    assert end.startswith("멈춤: 한 바퀴: 200도"), end
    assert jammed.torque_log[-1] == 0
    print(
        "selftest 통과: 걸림 없음, 120~150도 쓸림 찾기, 한 눈금 어긋난 끝, 200도에서 막히면 토크 끔"
    )


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "selftest":
        selftest()
    elif what == "read":
        show(Dynamixel())
    elif what == "turn":
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
            signal.signal(sig, lambda *_: sys.exit("신호를 받아 멈춘다"))
        table, end = turn(Dynamixel())
        report(table, end)
        print("기록:", save(table))
    else:
        raise SystemExit("read, turn, selftest 가운데 하나를 적는다")


if __name__ == "__main__":
    main()
