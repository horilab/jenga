"""리허설의 판 바깥과 일부러 넣는 고장의 시험 (갈래 007): 끊긴 판을 이을 때 가짜 탑과 손이 그대로 남는지 본다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_outside.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from faults import Faults  # pyright: ignore[reportMissingImports]
from outside import Outside  # pyright: ignore[reportMissingImports]
from real_hand import GRIPPED, PERSON, RealHand  # pyright: ignore[reportMissingImports]
from rehearse_many import turns_of  # pyright: ignore[reportMissingImports]
from test_tower_place import RULES, P  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import Done, Line
from jenga_msgs import StartGame

HERE = Line(to=Pose(xyz_mm=[0.0, 0.0, 0.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0]))


def outside(tmp_path: Path) -> Outside:
    file = tmp_path / "a.json"
    at = {"pad": "ws://x", "world": str(tmp_path / "a.world"), "fault": str(tmp_path / "a.fault")}
    file.write_text(json.dumps(at), "utf-8")
    return Outside(file)


def rehearse(before: Any = None) -> tuple[Any, Any, Any]:
    args = argparse.Namespace(
        rehearse=[175.0, 169.0, 0.91],
        layer_mm=18.17,
        slips="",
        drags="",
        misses=0,
        arm_off=(0.0, 0.0, 0.0),
        errors=None,
        seat=(0.0, 0.0),
        ready="11/0:45",
        person="",
    )
    silent: Any = Space(answer=lambda q: None, bot=Space(answer=lambda q: None))
    return pt.rehearsal(args, P, RULES, silent, before)


def test_tower_and_hand_of_a_run_that_died_come_back(tmp_path: Path) -> None:
    out = outside(tmp_path)
    answer, _, fakes = rehearse()
    hand = RealHand(lambda q: Done(), lambda text: None)
    answer(StartGame(rules=["normal@1"]))
    i = next(iter(fakes.world.blocks))
    fakes.world.blocks[i][0, 3] += 0.04
    fakes.world.held = i
    fakes.world._tool_block = np.eye(4)
    hand.tool, hand.sure = GRIPPED, True
    out.keep(fakes, hand)

    new = RealHand(lambda q: Done(), lambda text: None)
    assert new.tool == PERSON
    answer, world, again = rehearse(lambda f: out.back(f, new))
    answer(StartGame(rules=["normal@1"]))
    for k, T in fakes.world.blocks.items():
        assert np.array_equal(again.world.blocks[k], T), "사람은 탑을 반듯이 하지 않는다"
        assert world.blocks[k] is again.world.blocks[k], "가짜 장이 보는 탑도 이것이다"
    assert again.world.held == i and new.tool == GRIPPED and new.sure


def test_tower_is_built_once_in_a_run(tmp_path: Path) -> None:
    """도중에 팔이 서면 판을 다시 시작하는 물음이 한 번 더 온다: 그때 탑을 새로 쌓지 않는다."""
    assert not outside(tmp_path).back(None, None), "남긴 것이 없다"
    answer, world, _ = rehearse()
    answer(StartGame(rules=["normal@1"]))
    i = next(iter(world.blocks))
    world.blocks[i][0, 3] += 0.04
    before = {k: T.copy() for k, T in world.blocks.items()}
    answer(StartGame(rules=["normal@1"]))
    assert all(np.array_equal(world.blocks[k], T) for k, T in before.items())


def test_fault_comes_before_a_move_or_at_a_word() -> None:
    did: list[str] = []
    faults = Faults("press:2,die@벌려_잡기:2,stop@뺐다", lambda text: None)
    for name in ("press", "die", "stop"):
        faults.do[name] = lambda name=name: did.append(name)
    answer = faults.robot(lambda q: did.append("움직임"))
    answer(HERE)
    answer(HERE)
    answer(HERE)
    assert did == ["움직임", "press", "움직임", "움직임"]
    did.clear()
    for text in ("벌려 잡기: 쥠 True", "10층 +0: 뺐다", "벌려 잡기: 쥠 True", "뺐다"):
        faults.said(text)
    assert did == ["stop", "die"]


def test_the_pretend_person_takes_as_long_as_a_real_one_to_put_the_tool_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """12-27 실물 판의 첫 도구는 로봇이 기다린 지 16초 만에 물렸고, 그동안 로봇이 다음 후보들을 확인했다. 리허설의 가짜 사람은 바로 눌러 그
    길이 한 번도 지나가지 않았다."""
    now = [100.0]
    monkeypatch.setattr(pt.time, "monotonic", lambda: now[0])
    tool: Any = Space(note=lambda text: None, waiting=lambda: False)
    nobody: Any = None
    pt.pretend(tool, Faults("hands:15", lambda text: None), nobody, None, None, tmp_path)
    assert not tool.waiting()
    tool.note("도구를 기다린다")
    now[0] += 14.0
    assert tool.waiting()
    now[0] += 2.0
    assert not tool.waiting()


def test_run_after_the_first_keeps_the_options_but_not_the_faults() -> None:
    first, second, third = turns_of("--tries 5 --faults die:3 --far >> --faults press:2 >>")
    assert first == ["--tries", "5", "--faults", "die:3", "--far"]
    assert second == ["--tries", "5", "--far", "--resume", "--faults", "press:2"]
    assert third == ["--tries", "5", "--far", "--resume"]
