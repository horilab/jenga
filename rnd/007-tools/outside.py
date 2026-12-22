"""리허설의 판 바깥 (갈래 007, 2026-12-23): 프로그램이 꺼지거나 죽어도 그대로 남는 것들. 끊긴 판을 다시 띄워 잇는 것을 이것으로 해 본다.

- 탑과 손: 가짜 세상의 블록, 문 블록, 손가락에 걸린 도구. 판이 끝나거나 죽을 때 파일에 적고, 이어 가는 판이 읽는다.
- 사람: 잠금이 걸리면 게임패드 A를 누르고, 멈춤(B)도 누른다. 보호 정지를 풀고 자동 모드로 되돌리는 것(실물에서는 Claude가 한다)도 여기서
  한다. 프로그램 안의 가닥이라 프로그램이 죽으면 누르지 않는다: 물어보는 것이 없으면 사람도 누르지 않는다.
- 서보의 고장: `sim_fault.py`가 지켜보는 파일을 만든다.

`rehearse_many.py`가 판마다 이 셋의 자리를 적은 파일을 만들어 `--outside`로 준다. 시뮬레이션 로봇과 컨트롤러는 그동안 계속 떠 있다.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

REMOTE = Path("../horibot/target/release/horibot-remote.exe")
PRESS_S = 1.2
"""잠금이 걸린 뒤 누를 때까지 [s]: 컨트롤러는 건 지 1초가 안 된 잠금을 풀지 않는다"""
LOOK_S = 0.2
WORLD = ("blocks", "held", "_tool_block", "slips", "_next")
ROBOT = ("holding", "width_mm")
HAND = ("tool", "caught", "sure", "told", "drops")


class Outside:
    def __init__(self, file: Path) -> None:
        at = json.loads(file.read_text(encoding="utf-8"))
        self.url: str = at["pad"]
        self.world = Path(at["world"])
        self.fault = Path(at["fault"])

    # ---- 탑과 손 ----

    def keep(self, fakes: Any, hand: Any) -> None:
        """지금의 탑과 손을 적는다."""
        kept = {
            "world": {k: getattr(fakes.world, k) for k in WORLD},
            "robot": {k: getattr(fakes.robot, k) for k in ROBOT},
            "hand": {k: getattr(hand, k) for k in HAND},
        }
        self.world.write_bytes(pickle.dumps(kept))

    def back(self, fakes: Any, hand: Any) -> bool:
        """적어 둔 탑과 손으로 되돌린다. 적은 것이 없으면 거짓이다."""
        if not self.world.exists():
            return False
        kept = pickle.loads(self.world.read_bytes())
        blocks = kept["world"].pop("blocks")
        fakes.world.blocks.clear()  # 가짜 장도 이 사전을 본다: 바꿔 끼우지 않는다
        fakes.world.blocks.update(blocks)
        for thing, part in ((fakes.world, "world"), (fakes.robot, "robot"), (hand, "hand")):
            for name, value in kept[part].items():
                setattr(thing, name, value)
        return True

    def die(self, fakes: Any, hand: Any) -> None:
        """프로그램이 죽는다: 아무것도 치우지 못한다."""
        self.keep(fakes, hand)
        os._exit(9)

    # ---- 사람 ----

    def press(self, *words: str) -> None:
        """게임패드나 화면을 누른다."""
        subprocess.run([str(REMOTE), "--url", self.url, *words], capture_output=True, check=False)

    def person(self, robot: Any, over: threading.Event) -> None:
        """over가 설 때까지, 눌러야 할 것을 누른다."""
        since: float | None = None
        while not over.wait(LOOK_S):
            c = None if robot.state is None else robot.state.controller
            if c is None:
                continue
            if c.safety != "normal":
                self.press("recover")
            elif c.mode != "auto":
                self.press("mode", "auto")
            elif c.lock is None:
                since = None
            elif since is None:
                since = time.monotonic()
            elif time.monotonic() - since > PRESS_S:
                self.press("unlock")
                since = None

    # ---- 서보 ----

    def trip(self) -> None:
        self.fault.touch()
