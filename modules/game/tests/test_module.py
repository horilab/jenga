"""게임 모듈을 띄우개로 끝까지 돌린다 (0003의 9의 단계 3): 기록기 → 게임(가짜 셋). 게임이 탑을 다 쌓고 끝나면
띄우개가 기록기를 끈다. 판 폴더에 판 정보, 값 파일 복사, 수 기록, 버스 기록이 남는다 (0003의 6).
"""

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest
from mcap.reader import make_reader

from horilab_msgs import RunInfo, StepRecord
from horilab_runtime import free_endpoint, open_router
from horilab_runtime.launch import Launcher, ProcessSpec, StackSpec
from jenga_game import BUILT

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def test_the_game_module_builds_the_tower_and_the_run_is_recorded(
    router: str, tmp_path: Path
) -> None:
    stack = StackSpec(
        app="jenga",
        name="build",
        kind="fake",
        router=router,
        records=str(tmp_path / "records"),
        process=[
            ProcessSpec(name="recorder", cmd=["python", "-m", "horilab_record"]),
            ProcessSpec(name="game", cmd=["python", "-m", "jenga_game", "--fake"]),
        ],
    )
    lines: list[str] = []
    launcher = Launcher(stack, root=ROOT, out=lines.append)
    assert launcher.run() == 0, "\n".join(lines)
    run_dir = launcher.run_dir
    assert run_dir is not None

    info = RunInfo.model_validate_json((run_dir / "game.json").read_text(encoding="utf-8"))
    assert (info.app, info.kind, info.ended, info.name) == ("jenga", "fake", "built", run_dir.name)
    assert info.commits["jenga"] != ""
    assert (run_dir / "settings" / "params" / "jenga.toml").is_file()

    steps = [
        StepRecord.model_validate_json(line)
        for line in (run_dir / "moves.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    asks = [s for s in steps if s.phase == "ask"]
    assert len(steps) == 2 * len(asks), "물음마다 앞뒤로 남는다"
    assert asks[-1].type == "Lock" and asks[-1].body == {"reason": BUILT}

    with (run_dir / "bus" / "bus.mcap").open("rb") as f:
        rows = [(c.topic, m.data) for _, c, m in make_reader(f).iter_messages()]
    topics = Counter(topic for topic, _ in rows)
    assert topics["jenga/steps/game"] == len(steps), "버스 기록에도 물음 기록이 빠짐없이 든다"
    assert topics["jenga/run"] == 1
    states = [
        json.loads(data)["body"]["state"] for topic, data in rows if topic == "jenga/health/game"
    ]
    assert states == ["starting", "ok", "stopping"]
