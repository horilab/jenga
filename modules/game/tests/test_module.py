"""게임 모듈을 띄우개로 끝까지 돌린다 (0003의 9의 단계 8): 기록기 → 정책 실행기 → 게임(가짜 셋). 게임이 탑을 다
쌓고 판 하나를 끝까지 두면 띄우개가 거꾸로 끈다. 판 폴더에 판 정보, 값 파일 복사, 수 기록, 버스 기록이 남는다 (0003의 6).
"""

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest
from mcap.reader import make_reader

from horilab_msgs import StepRecord
from horilab_runtime import free_endpoint, open_router
from horilab_runtime.launch import Launcher, ProcessSpec, StackSpec
from jenga_game import BUILT, HUMAN_TURN
from jenga_msgs import GameInfo

ROOT = Path(__file__).resolve().parents[3]
RUNNER = [
    "python",
    "-m",
    "horilab_runner",
    "--policy",
    "params/policies/select-0.toml",
    "--policy",
    "params/policies/skill-0.toml",
    "--policy",
    "params/policies/judge-0.toml",
    "--policy",
    "params/policies/push-0.toml",
    "--seed",
    "5",
]


def reason(step: StepRecord) -> str:
    """잠금 물음의 까닭."""
    assert isinstance(step.body, dict)
    return str(step.body["reason"])


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def test_the_game_module_builds_the_tower_plays_a_game_and_the_run_is_recorded(
    router: str, tmp_path: Path
) -> None:
    game = ["python", "-m", "jenga_game", "--fake", "--rules", "hard@1", "--first", "human"]
    stack = StackSpec(
        app="jenga",
        name="game",
        kind="fake",
        router=router,
        records=str(tmp_path / "records"),
        process=[
            ProcessSpec(name="recorder", cmd=["python", "-m", "horilab_record"]),
            ProcessSpec(name="runner", cmd=RUNNER),
            ProcessSpec(name="game", cmd=game),
        ],
    )
    lines: list[str] = []
    launcher = Launcher(stack, root=ROOT, out=lines.append)
    assert launcher.run() == 0, "\n".join(lines)
    run_dir = launcher.run_dir
    assert run_dir is not None

    info = GameInfo.model_validate_json((run_dir / "game.json").read_text(encoding="utf-8"))
    assert (info.app, info.kind, info.ended, info.name) == ("jenga", "fake", "played", run_dir.name)
    assert info.commits["jenga"] != ""
    assert (info.seed, info.policies) == (
        5,
        {"select": "0", "skill": "0", "judge": "0", "push": "0"},
    )
    assert info.rules is not None and info.rules.label == "hard@1"
    assert info.first == "human" and info.result is not None
    assert (run_dir / "settings" / "params" / "jenga.toml").is_file()
    assert (run_dir / "settings" / "params" / "rules" / "hard.toml").is_file()

    steps = [
        StepRecord.model_validate_json(line)
        for line in (run_dir / "moves.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    asks = [s for s in steps if s.phase == "ask"]
    assert len(steps) == 2 * len(asks), "물음마다 앞뒤로 남는다"
    kinds = Counter(s.type for s in asks)
    assert kinds["StartGame"] == 1 and kinds["SelectRequest"] > 0 and kinds["SkillRequest"] > 0
    assert kinds["JudgeRequest"] > 0 and kinds["Attempt"] > 0, "판단 물음과 시도 기록도 남는다"
    locks = [reason(s) for s in asks if s.type == "Lock"]
    assert HUMAN_TURN in locks[locks.index(BUILT) :], "쌓은 뒤 판을 둔다"
    assert locks[-1].startswith("판이 끝났습니다")

    with (run_dir / "bus" / "bus.mcap").open("rb") as f:
        rows = [(c.topic, m.data) for _, c, m in make_reader(f).iter_messages()]
    topics = Counter(topic for topic, _ in rows)
    assert topics["jenga/steps/game"] == len(steps), "버스 기록에도 물음 기록이 빠짐없이 든다"
    assert topics["jenga/decisions/select"] == kinds["SelectRequest"], (
        "정책 결정도 버스 기록에 든다"
    )
    assert topics["jenga/decisions/skill"] == kinds["SkillRequest"]
    assert topics["jenga/run"] == 1
    states = [
        json.loads(data)["body"]["state"] for topic, data in rows if topic == "jenga/health/game"
    ]
    assert states == ["starting", "ok", "stopping"]
