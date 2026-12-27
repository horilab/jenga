"""판을 이어서 하기 (갈래 007, 2026-12-23): 꺼지거나 죽은 판이 남긴 것으로, 탑을 다시 둘러보지 않고 멈춘 데서 이어 간다.

사용자 2026-12-22·23: "탑은 앆까 봤잖아 왜 또 둘러보냐고", "도구 떨어뜨리더니 한참동안 혼자 뭐 쿵짝쿵짝 하더니 갑자기 탑보기 부터 다시 한다고
하고". 새로 띄운 프로그램은 앞 판이 본 탑을 몰라 처음부터 다시 봤다.

- 움직이기 전마다 판 폴더의 resume.json에 믿는 탑, 밀고 뺀 것, 손에 든 것을 적는다 (`Keeper.before`): 어디서 죽어도 그때까지 안 것이 남는다.
- 다음 판은 같은 묶음의 가장 새 판 폴더에서 그것을 읽는다 (`latest`). 새로 시작한 판은 빈 것부터 적으므로, 더 옛 판의 것을 잘못 잇지 않는다.
- 마지막으로 둘러본 뒤 탑을 건드리지 않았으면(`Known.clean`) 둘러보지 않는다. 건드렸으면 한 곳에서만 본다. 그 사이 탑이 조금 옮겨졌어도, 손을
  대기 직전에 가까이서 재어 고친다 (`tower_aim`). 탑을 새로 쌓았으면 이어받지 않고 새로 시작한다 (`push_tower`의 fresh).
"""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from pydantic import BaseModel, ConfigDict, ValidationError

from horilab_msgs import Pose
from horilab_robot import Grip, Line, Lock, PathTo, Rest, Wake
from jenga_msgs import TowerState
from jenga_tower import TowerGeometry
from jenga_tower.params import TowerPlace

FILE = "resume.json"
MAX_AGE_S = 3 * 3600.0
"""이보다 오래된 것은 잇지 않는다: 그 사이 탑을 새로 쌓았다"""
CLEARED = "cleared"
"""치우기만 한 판의 끝: 다음 판은 처음부터 본다"""

Key = tuple[int, int]
Way = tuple[int, int, int]


class Known(BaseModel):
    """이어 가는 데 드는 것."""

    model_config = ConfigDict(ser_json_inf_nan="constants")

    # 탑 (`QuickGame`)
    tower: TowerPlace
    state: TowerState
    hunting: bool
    outs: list[td.Out]
    depth_at: dict[str, td.Place]
    grab_blocked: list[tuple[int, int, int, int]]
    # 손
    hand: str | None
    """빼내어 든 블록"""
    pending: Way | None
    """물러 간 블록: 물었지만 아직 탑에 있을 수 있다"""
    tool_on: bool
    # 한 일 (`Play`)
    clean: bool
    """마지막으로 둘러본 뒤 탑을 건드리지 않았다"""
    pushing: Key | None
    """도구가 밀던 블록"""
    result: dict[str, Any]
    mine: list[Key]
    stuck: list[Key]
    carried: list[Key]
    left: list[Way]
    seen_out: list[Way]
    fails: list[tuple[Key, int]]
    laid: dict[str, Pose]
    drift: list[float]
    # 팔과 카메라가 배운 것 (`ToolArm`)
    look_us: float | None
    bare_us: float
    near_us: float
    grabs: list[tuple[Key, int]]
    away: list[Key]
    unread: bool
    fixes: dict[str, list[list[float]]]
    nudges: list[tuple[Key, list[float]]]
    # 사람과 번갈아 두기 (`Person`)
    facing: bool = False
    turn_of_person: str = ""


class Saved(BaseModel):
    at: float
    """적은 때 (벽시계 [s])"""
    ended: str = ""
    """played면 다 둔 판, shutdown이면 껐고, error면 틀어졌다. 비었으면 도는 중이거나 죽었다"""
    known: Known | None = None
    """없으면 탑을 아직 못 본 판이다"""

    def told(self) -> str:
        """사람이 볼 한 줄."""
        if self.known is None:
            return "이어받을 것이 없다"
        k, r = self.known, self.known.result
        ends = {"played": "다 둔 판", "shutdown": "끈 판", "error": "틀어진 판"}
        look = "둘러보지 않고" if k.clean else "한 곳에서만 보고"
        did = f"시도 {r['tries']}번, 밀어 냄 {r['pushed']}, 위에 놓음 {r['placed']}"
        at = time.strftime("%H:%M", time.localtime(self.at))
        return f"{at}의 {ends.get(self.ended, '끊긴 판')}을 {look} 잇는다 ({did})"


def know(g: Any, play: Any, tool: Any) -> Known:
    """지금 아는 것."""
    return Known(
        tower=g.p.tower,
        state=g.state,
        hunting=g.hunting,
        outs=list(g.outs.values()),
        depth_at=g.depth_at,
        grab_blocked=sorted(g.grab_blocked),
        hand=g.hand,
        pending=g.pending,
        tool_on=tool.on or tool.holding,
        clean=play.clean,
        pushing=play.pushing,
        result=dict(vars(play.result)),
        mine=sorted(play.mine),
        stuck=sorted(play.stuck),
        carried=sorted(play.carried),
        left=play.left,
        seen_out=list(play.known.values()),
        fails=list(play.fails.items()),
        laid=play.laid,
        drift=np.asarray(play.seen_drift, float).tolist(),
        look_us=tool.look_us,
        bare_us=tool.bare_us,
        near_us=tool.near_us,
        grabs=list(tool.grabs.items()),
        away=sorted(tool.away),
        unread=tool.unread,
        fixes={view: T.tolist() for view, T in tool.fixes.items()},
        nudges=[(face, v.tolist()) for face, v in tool.nudges.items()],
        facing=play.person.facing,
        turn_of_person=play.person.step,
    )


def carry_on(saved: Saved, g: Any, play: Any, tool: Any) -> None:
    """앞 판이 알던 것을 새로 만든 게임·판·팔에 넣는다. 로봇에는 아무것도 묻지 않는다."""
    known = saved.known
    assert known is not None
    g.p = replace(g.p, tower=known.tower)
    g.geom = TowerGeometry(g.p)
    g.state, g.hunting = known.state, known.hunting
    g.outs = {(o.layer, o.index): o for o in known.outs}
    g.depth_at = dict(known.depth_at)
    g.grab_blocked = set(known.grab_blocked)
    g.hand, g.pending = known.hand, known.pending
    for name, value in known.result.items():
        setattr(play.result, name, value)
    play.mine, play.stuck, play.carried = set(known.mine), set(known.stuck), set(known.carried)
    play.left = list(known.left)
    play.known = {b[:2]: b for b in known.seen_out}
    play.fails = Counter(dict(known.fails))
    play.laid = dict(known.laid)
    play.seen_drift = np.array(known.drift)
    play.looked, play.clean, play.pushing = True, known.clean, known.pushing
    play.cut_off()
    tool.on = known.tool_on
    tool.look_us, tool.bare_us, tool.near_us = known.look_us, known.bare_us, known.near_us
    tool.grabs = Counter(dict(known.grabs))
    tool.away, tool.unread = set(known.away), known.unread
    tool.fixes = {view: np.array(T) for view, T in known.fixes.items()}
    tool.nudges = {face: np.array(v) for face, v in known.nudges}
    play.person.facing, play.person.step = known.facing, known.turn_of_person
    g.facing = known.facing
    if saved.ended == "played":
        play.again()


class Keeper:
    """판 폴더에 이어받을 것을 적는다. 못 적어도 판은 이어 간다."""

    def __init__(self, run_dir: Path, g: Any, play: Any, tool: Any) -> None:
        self.file = run_dir / FILE
        self.g, self.play, self.tool = g, play, tool
        self.failed = False

    def save(self, ended: str = "") -> None:
        """지금 아는 것을 적는다."""
        try:
            self.write(ended)
        except Exception as error:
            if not self.failed:
                self.tool.note(f"이어받을 것을 못 적었다: {type(error).__name__} {error}")
            self.failed = True

    def write(self, ended: str) -> None:
        """쓰다 죽어도 앞엣것이 남게, 다 쓴 뒤에 이름을 바꾼다."""
        known = None
        if self.play.looked and ended != CLEARED:
            known = know(self.g, self.play, self.tool)
        text = Saved(at=time.time(), ended=ended, known=known).model_dump_json(indent=1)
        half = self.file.with_suffix(".tmp")
        half.write_text(text + "\n", encoding="utf-8")
        for k in range(5):  # 윈도: 누가 읽는 동안에는 바꾸지 못한다
            try:
                os.replace(half, self.file)
                return
            except PermissionError:
                if k == 4:
                    raise
                time.sleep(0.02 * (k + 1))

    def before(self, answer: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """움직이기 전마다, 사람을 기다리기 전마다 적는 로봇. 밀기의 걸음마다는 적지 않는다 (민 것은 그 앞에서 적었다)."""

        def respond(q: Any) -> Any:
            if isinstance(q, PathTo | Line | Grip | Lock | Wake | Rest):
                self.save()
            return answer(q)

        return respond


def newest(run_dir: Path) -> tuple[Path, Saved] | None:
    """같은 묶음(폴더 이름의 날짜·시각 뒤)의 가장 새 판의 폴더와, 그 판이 남긴 것. 그 판이 탑을 못 봤거나 읽을 수 없으면 없다: 더 옛 판으로
    거슬러 가지 않는다."""
    kind = run_dir.name.split("_", 2)[-1]
    runs = [d for d in run_dir.parent.glob(f"*_{kind}") if (d / FILE).is_file()]
    if not runs:
        return None
    run = max(runs, key=lambda d: d.name)
    try:
        saved = Saved.model_validate_json((run / FILE).read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None
    return None if saved.known is None else (run, saved)


def latest(run_dir: Path, now: float) -> tuple[Path, Saved] | None:
    """이어받을 것과 그 판 폴더. 너무 오래된 것은 잇지 않는다."""
    found = newest(run_dir)
    return None if found is None or now - found[1].at > MAX_AGE_S else found


def mine_before(run_dir: Path) -> set[Key]:
    """앞 판에서 로봇이 건드린 블록. 오래돼 잇지 않는 판이라도 탑을 새로 쌓지 않았으면, 나와 있는 그 블록은 사람이 밀어 준 것이 아니다."""
    found = newest(run_dir)
    known = None if found is None else found[1].known
    return set() if known is None else set(known.mine)
