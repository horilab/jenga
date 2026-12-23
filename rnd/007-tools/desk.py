"""막힌 자리에서 곁에 묻기 (갈래 007, 2026-12-23).

시험하는 저녁에는 하나가 막혀도 판을 끝내지 않는다. 판이 스스로 정하지 못하거나 틀리게 정했을 때, 그 자리의 장을 그려 남기고 곁(Claude)의 답을
기다린다. 답이 없으면 로봇이 정한 대로 간다. 제대로 고치는 것은 다음 날이다. 사용자 2026-12-23: "다시 실물테스트 하려고 하면 뭐 진행도 못하고 뭐가
안맞느니 계속 그러는게 지금 몇주째라고", "1, 2 번은 그래도 방향은 잘잡은거 같아".

- 물음 하나: 판 폴더 tool/ask/의 `NN.jpg`(지금 장에 믿는 블록과 도구 끝을 겹쳐 그린 것)와 `NN.json`(물음, 고를 말과 뜻)을 남기고 "정해 주세요 NN: …"
  한 줄을 말한 뒤 `NN.txt`를 기다린다. 첫 낱말이 답이고 뒤는 값이다 ("nudge 3 0 0").
- 어느 물음에나 할 수 있는 말: `wait 초` 더 기다린다. `look [노출 µs]` 사진을 다시 찍는다. `do 파일` 그 파이썬 파일을 판 안에서 돌린다 (`names`의
  이름을 안다). 뒤의 둘은 새 그림(`NN-2.jpg` …)과 같이 다시 묻는다.
- 끼어들기: `pause` 파일이 생기면 다음 움직임 앞에서 서서 묻는다 (`before`).
"""

from __future__ import annotations

import json
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from horilab_robot import Grip, GuardedLine, Line, PathTo, Rest, Wake

POLL_S = 0.2
PAUSE_S = 600.0
"""끼어들어 세운 뒤에는 이만큼 기다린다 [s]: 곁이 보고 있다"""
NO_ANSWER = "-"
"""리허설의 답: 이 물음에는 답하지 않는다"""


@dataclass(frozen=True)
class Answer:
    word: str
    values: tuple[float, ...] = ()
    given: bool = False
    """곁이 정했다. 거짓이면 답이 없어 로봇이 정한 대로다"""


class Skip(Exception):
    """곁에서 하던 일을 접으라고 했다."""


class Desk:
    def __init__(
        self,
        folder: Path | None = None,
        say: Callable[[str], None] = lambda text: None,
        wait_s: float = 0.0,
        script: Iterable[str] = (),
        quit: Callable[[], bool] = lambda: False,
    ) -> None:
        self.folder = folder
        """물음과 그림을 두는 곳. 없으면 남기지 않는다"""
        self.say = say
        self.wait_s = wait_s
        """답을 기다리는 시간. 0이면 바로 로봇이 정한 대로 간다"""
        self.script = deque(script)
        """미리 정해 둔 답 (리허설)"""
        self.quit = quit
        """끄기 신호를 받았다: 더 기다리지 않는다"""
        self.draw: Callable[[Path, float | None], None] | None = None
        """지금 장을 그려 그 파일에 남긴다 (노출 [µs]을 주면 그것으로 찍는다)"""
        self.names: Callable[[], dict[str, Any]] = dict
        """`do` 파일이 쓰는 이름들"""
        self.through: tuple[type[Exception], ...] = ()
        """`do` 파일에서 나도 삼키지 않는 것 (팔이 섰다, 끄기 신호)"""
        self.pause: Path | None = None
        self.jobs = 0
        """접을 수 있는 일을 하는 중이다 (`Play.one`)"""
        self.asked: list[dict[str, Any]] = []

    # ---- 묻기 ----

    def ask(
        self, what: str, words: Mapping[str, str], default: str, wait_s: float | None = None
    ) -> Answer:
        """what을 묻는다. words는 고를 말과 그 뜻이고, 답이 없으면 default다."""
        limit = self.wait_s if wait_s is None else wait_s
        n = len(self.asked) + 1
        row: dict[str, Any] = {"n": n, "what": what, "words": dict(words), "default": default}
        self.asked.append(row)
        t0 = time.monotonic()
        answer = self.hear(n, row, limit)
        said = " ".join([answer.word, *(f"{v:g}" for v in answer.values)])
        row |= {"answer": said, "given": answer.given, "took_s": round(time.monotonic() - t0, 1)}
        self.write(n, row)
        by = "곁에서 정했다" if answer.given else "답이 없어 로봇이 정한 대로 간다"
        self.say(f"정함 {n:02d}: {said} ({by}, {row['took_s']}초)")
        return answer

    def hear(self, n: int, row: dict[str, Any], limit: float) -> Answer:
        """그림을 남기고 물은 뒤 답을 기다린다."""
        words, default = row["words"], row["default"]
        shown, us, fresh, until = 0, None, True, 0.0
        while True:
            if fresh:
                shown, fresh = shown + 1, False
                picture = self.show(f"{n:02d}{f'-{shown}' if shown > 1 else ''}.jpg", us)
                self.write(n, row)
                self.say(
                    f"정해 주세요 {n:02d}: {row['what']} [{' | '.join(words)}]"
                    f" {limit:.0f}초 뒤에는 {default} {picture}"
                )
                until = time.monotonic() + limit
            text = self.heard(n)
            if text is None:
                if self.quit() or time.monotonic() >= until:
                    return Answer(default)
                time.sleep(POLL_S)
                continue
            word, _, rest = text.partition(" ")
            word = word.lower()
            if word == NO_ANSWER:
                return Answer(default)
            if word == "do":
                self.run(rest.strip())
                fresh, us = True, None
                continue
            try:
                values = tuple(float(v) for v in rest.replace(",", " ").split())
            except ValueError:
                word = ""
                values = ()
            if word == "wait":
                until = time.monotonic() + (values[0] if values else limit)
                self.say(f"{n:02d}: 더 기다린다")
            elif word == "look":
                fresh, us = True, values[0] if values else None
            elif word in words:
                return Answer(word, values, True)
            else:
                self.say(f"{n:02d}: 모르는 답이다: {text!r} [{' | '.join(words)}]")
                until = max(until, time.monotonic() + limit)

    def show(self, name: str, us: float | None) -> str:
        """그림을 남기고 그 자리를 낸다. 못 남겨도 묻는다."""
        if self.folder is None or self.draw is None:
            return ""
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.draw(self.folder / name, us)
            return str(self.folder / name)
        except self.through:
            raise
        except Exception as error:
            self.say(f"그림을 못 남겼다: {type(error).__name__} {error}")
            return str(self.folder)

    def write(self, n: int, row: dict[str, Any]) -> None:
        if self.folder is None:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            text = json.dumps(row, ensure_ascii=False, indent=1)
            (self.folder / f"{n:02d}.json").write_text(text + "\n", encoding="utf-8")
        except OSError as error:
            self.say(f"물음을 못 적었다: {error}")

    def heard(self, n: int) -> str | None:
        """곁이 쓴 답. 읽은 것은 이름을 바꿔 두어, 다음에 쓴 것과 헷갈리지 않는다."""
        if self.script:
            return self.script.popleft().strip()
        if self.folder is None:
            return None
        file = self.folder / f"{n:02d}.txt"
        try:
            text = file.read_text(encoding="utf-8-sig").strip()
            if not text:
                return None  # 아직 쓰는 중이다
            k = 1 + len(list(self.folder.glob(f"{n:02d}-답*.txt")))
            file.replace(self.folder / f"{n:02d}-답{k}.txt")
        except (OSError, UnicodeDecodeError):
            return None
        return text

    def run(self, name: str) -> None:
        """곁이 쓴 파이썬 파일을 판 안에서 돌린다. 틀어져도 판은 그대로다."""
        file = Path(name) if self.folder is None else self.folder / name
        try:
            code = compile(file.read_text(encoding="utf-8-sig"), str(file), "exec")
            exec(code, self.names())
            self.say(f"{file.name}: 돌렸다")
        except self.through:
            raise
        except Exception as error:
            traceback.print_exc()
            self.say(f"{file.name}: 틀어졌다 ({type(error).__name__} {error})")

    # ---- 끼어들기 ----

    def paused(self) -> bool:
        """`pause` 파일이 있었다 (지운다)."""
        if self.pause is None or not self.pause.exists():
            return False
        try:
            self.pause.unlink()
        except FileNotFoundError:
            return False
        except PermissionError:  # 쓰는 중이다: 다음 움직임 앞에서 선다
            return False
        return True

    def before(self, answer: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """움직이기 전마다 곁이 끼어들었는지 보는 로봇."""

        def respond(q: Any) -> Any:
            if isinstance(q, PathTo | Line | GuardedLine | Grip | Wake | Rest) and self.paused():
                words = {"go": "이어 간다"}
                if self.jobs:
                    words["skip"] = "하던 일을 접고 다음 일로 간다"
                what = f"{type(q).__name__} 앞에 섰다"
                if self.ask(what, words, "go", PAUSE_S if self.wait_s else 0.0).word == "skip":
                    raise Skip("곁에서 접으라고 했다")
            return answer(q)

        return respond
