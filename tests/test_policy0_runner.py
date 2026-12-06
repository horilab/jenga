"""정책 0판을 명세 파일로 실행기에 올려 버스로 묻는다 (0003의 5): 게임이 쓸 길 그대로다 (단계 8에서 게임이 묻는다)."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from horilab_msgs import Pose
from horilab_policy import load_spec, make_policy
from horilab_runner import Runner, ask
from horilab_runtime import Module, free_endpoint, open_router, open_session
from jenga_msgs import (
    Block,
    SelectAnswer,
    SelectRequest,
    SkillAnswer,
    SkillRequest,
    Slot,
    TowerState,
)
from jenga_tower import RuleEngine, Turn, load_rules

ROOT = Path(__file__).resolve().parents[1]
POSE = Pose(xyz_mm=[0.0, 0.0, 0.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def test_the_game_asks_policy_0_over_the_bus(router: str) -> None:
    policies = [
        make_policy(load_spec(ROOT / "params" / "policies" / name))
        for name in ("select-0.toml", "skill-0.toml")
    ]
    rules = load_rules(ROOT / "params" / "rules" / "normal.toml")
    engine = RuleEngine(rules)
    keys = [(layer, index) for layer in range(1, 14) for index in (-1, 0, 1)]
    tower = TowerState(
        t_ms=0,
        slots=[
            Block(pose=POSE, slot=Slot.model_validate({"layer": k[0], "index": k[1]})) for k in keys
        ],
    )
    turn = Turn("robot")
    candidates = engine.candidates(turn, tower)
    request = SelectRequest(
        rules=rules.label,
        tower=tower,
        candidates=[Slot.model_validate({"layer": k[0], "index": k[1]}) for k in candidates],
        attempts_left=engine.attempts_left(turn),
    )
    with (
        Module("jenga", "runner", router=router) as m,
        Runner(m, policies, seed=1),
        open_session(router) as game,
    ):
        choice = ask(game, "jenga", "select", request, SelectAnswer)
        first = choice.ranked[0].slot
        skill = ask(
            game,
            "jenga",
            "skill",
            SkillRequest(rules=rules.label, slot=first, last_attempt=engine.last_attempt(turn)),
            SkillAnswer,
        )
    assert len(choice.ranked) == len(candidates) == 9 * 3  # 로봇은 4~12층 (13층 탑)
    assert first.index == 0, "양옆이 다 있는 가운데 블록부터"
    assert skill.action == "push"
