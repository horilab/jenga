"""돌림판 서보를 줄로 부린다 (갈래 006, 2026-12-24): 판 도구가 ssh로 hori3에 띄워 두고 판을 돌린다.

hori3의 ~/turntable에서 돈다 (first_turn.py 옆):
  $HOME/.local/bin/uv run --no-project --exclude-newer 2026-12-06 --with dynamixel-sdk python -I turn_server.py
  python3 -I turn_server.py selftest     # 서보 없이 흉내로 본다

말은 한 줄, 답도 한 줄(JSON)이다. 뜨면 먼저 지금 각을 낸다. 각은 서보가 세는 것이고(위에서 보아 도는 쪽은 판 도구가 잰다) 여러 바퀴를
이어 센다.
  read         → {"deg": 지금 각}
  turn <각>    → 그 각까지 돌리고 선 각을 낸다. 못 가면 {"stuck": 까닭, "deg": 선 각}

토크는 처음 turn 때 켜고, 줄이 끝나거나 신호를 받으면 끈다. 켜져 있는 동안은 0.1초마다 읽어 서보의 감시(0.3초 동안 말이 없으면 멈춤)를
달랜다. 걸리면 뒤로 조금 물렀다가 다시 간다 (REVERSE_DEG, 두 번).
"""

from __future__ import annotations

import json
import queue
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import first_turn as ft  # pyright: ignore[reportMissingImports] (같은 폴더)

REVERSE_DEG = 6.0
"""걸리면 이만큼 뒤로 물렀다가 다시 간다"""
CLOSE_DEG = 0.5
"""선 자리가 이보다 벗어나면 벗어난 만큼 더 시켜 한 번 고친다"""


class Server:
    def __init__(self, bus: ft.Bus) -> None:
        self.bus = bus
        self.table = ft.Turntable(bus)
        self.on = False

    def deg(self) -> float:
        return self.bus.read(ft.POSITION) * 360.0 / ft.TICKS

    def start(self) -> float:
        """토크를 켠다. 켜며 서보가 바퀴 수를 잊었으면 그만큼(360°의 배수)을 낸다."""
        before = self.deg()
        self.table.start()
        self.table.home = 0  # 각을 처음 자리가 아니라 서보의 0에서 센다
        self.on = True
        return 360.0 * round((self.deg() - before) / 360.0)

    def turn(self, goal: float) -> dict[str, Any]:
        if not self.on:
            goal += self.start()
        why = ""
        for _ in range(3):
            try:
                off = self.table.go("돌리기", goal, ft.QUARTER)
                if abs(off) > CLOSE_DEG:
                    self.table.go("고치기", goal - off, ft.SLOW)
                return {"deg": round(self.deg(), 3)}
            except ft.Stopped as stopped:
                why = str(stopped)
                here = self.deg()
                back = here - REVERSE_DEG if goal > here else here + REVERSE_DEG
                try:
                    self.table.go("물러나기", back, ft.SLOW)
                except ft.Stopped as again:
                    why += f"; {again}"
        self.bus.write(ft.GOAL, self.bus.read(ft.POSITION))  # 더 밀지 않고 그 자리에 있는다
        return {"stuck": why, "deg": round(self.deg(), 3)}

    def answer(self, line: str) -> dict[str, Any]:
        words = line.split()
        if words[:1] == ["turn"] and len(words) == 2:
            return self.turn(float(words[1]))
        if words == ["read"]:
            return {"deg": round(self.deg(), 3)}
        return {"error": f"모르는 말: {line.strip()}"}

    def serve(self, next_line: Callable[[float], str | None], tell: Callable[[Any], None]) -> None:
        """next_line(초)는 그 안에 온 줄이나 ""(없음), 끝났으면 None이다."""
        try:
            tell({"deg": round(self.deg(), 3)})
            while (line := next_line(0.1)) is not None:
                if not line.strip():
                    if self.on:
                        self.bus.read(ft.POSITION)
                    continue
                try:
                    tell(self.answer(line))
                except (RuntimeError, ValueError) as error:
                    tell({"error": f"{type(error).__name__}: {error}"})
        finally:
            if self.on:
                self.table.stop()
            tell({"off": True})


def main() -> None:
    lines: queue.Queue[str | None] = queue.Queue()

    def listen() -> None:
        for line in sys.stdin:
            lines.put(line)
        lines.put(None)

    def next_line(timeout: float) -> str | None:
        try:
            return lines.get(timeout=timeout)
        except queue.Empty:
            return ""

    def tell(answer: Any) -> None:
        try:
            print(json.dumps(answer, ensure_ascii=False), flush=True)
        except OSError:  # 듣는 쪽이 없다: 토크는 그래도 끈다
            pass

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
        signal.signal(sig, lambda *_: sys.exit(0))
    try:
        bus = ft.Dynamixel()
    except SystemExit as why:
        tell({"error": str(why)})
        return
    threading.Thread(target=listen, daemon=True).start()
    Server(bus).serve(next_line, tell)


def selftest() -> None:
    def talk(bus: Any, said: list[str]) -> list[Any]:
        heard: list[Any] = []
        lines = iter([*said, None])
        Server(bus).serve(lambda _: next(lines), heard.append)
        return heard

    fake = ft.Fake()
    start = fake.pos * 360.0 / ft.TICKS
    heard = talk(fake, ["read", "", f"turn {start + 90:.2f}", "", "turn 20", "what"])
    assert abs(heard[0]["deg"] - start) < 0.1 and abs(heard[1]["deg"] - start) < 0.1, heard
    assert abs(heard[2]["deg"] - start - 90) < 0.2, heard
    assert abs(heard[3]["deg"] - 20) < 0.2, heard
    assert "error" in heard[4] and heard[5] == {"off": True}, heard
    assert fake.torque_log[-1] == 0, "끝나면 토크를 끈다"

    quiet = ft.Fake()
    talk(quiet, ["read", "read"])
    assert 1 not in quiet.torque_log, "읽기만 하면 토크를 켜지 않는다"

    jammed = ft.Fake(jam=40.0)
    start = jammed.pos * 360.0 / ft.TICKS
    heard = talk(jammed, [f"turn {start + 90:.2f}"])
    assert "stuck" in heard[1] and abs(heard[1]["deg"] - start - 40) < 8, heard
    assert jammed.torque_log[-1] == 0

    class Forgets(ft.Fake):
        """토크를 켤 때 바퀴 수를 잊는 서보."""

        def write(self, reg: ft.Reg, value: int) -> None:
            if reg == ft.MODE:
                self.pos = self.want = self.pos % ft.TICKS
                self.home = self.pos
            super().write(reg, value)

    far = Forgets()
    far.pos = far.want = far.home = 1000.0 + 2 * ft.TICKS
    start = far.pos * 360.0 / ft.TICKS
    heard = talk(far, [f"turn {start + 90:.2f}"])
    turned = max(abs(r) for r in (heard[1]["deg"] - (start - 720) - 90,))
    assert turned < 0.2, heard
    print("selftest 통과: 읽기, 돌리기, 걸림, 바퀴 수를 잊은 서보, 끝나면 토크 끔")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        main()
