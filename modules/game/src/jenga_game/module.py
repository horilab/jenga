"""게임 모듈 (0003의 1, 2): 띄우개가 `python -m jenga_game`으로 띄운다.

지금은 가짜 셋으로만 돈다 (`--fake`, 0003의 9의 단계 3): 로봇, 세상, 인식을 프로세스 안에서 흉내 내고, 모듈 틀, 수 기록,
판 정보, 기록기를 끝까지 써 본다. 로봇과 인식을 버스로 묻는 길은 버스 어댑터와 같이 더한다 (단계 5).

판 폴더 (0003의 6): game.json(판 정보), settings/(값 파일 복사), moves.jsonl(물음마다 앞뒤 기록). bus/는 기록기가 쓴다.
기록기가 없으면 수를 두지 않는다.
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from horilab_msgs import RunInfo, RunKind, StepRecord
from horilab_runtime import Executor, Interrupted, Module, keys, repo_commit
from jenga_game.fake import fake_setup
from jenga_game.stacking import build_tower
from jenga_tower import JengaParams, load_params

RECORDER = "recorder"
"""기록기의 모듈 이름 (묶음 파일)"""
RECORDER_WAIT_S = 10.0
GAME_FILE = "game.json"
MOVES_FILE = "moves.jsonl"
SETTINGS_DIR = "settings"


def _save(run_dir: Path, info: RunInfo) -> None:
    (run_dir / GAME_FILE).write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")


def play(m: Module, params: JengaParams, params_dir: Path) -> int:
    """가짜 셋으로 처음 쌓기를 한 판 돈다. 돌려주는 값은 종료 코드다."""
    run_dir = m.run_dir
    if run_dir is None:
        m.health("error", "판 폴더가 없다: 띄우개로 띄운다")
        return 2
    if not m.wait_alive(RECORDER, RECORDER_WAIT_S):
        m.health("error", "기록기가 없어 수를 두지 않는다 (0003의 6)")
        return 2
    kind: RunKind = "fake" if m.run_kind is None else m.run_kind
    info = RunInfo(
        app=m.app,
        name=run_dir.name,
        kind=kind,
        started=datetime.now().astimezone().isoformat(timespec="seconds"),
        commits={"jenga": repo_commit(Path.cwd())},
    )
    _save(run_dir, info)
    shutil.copytree(params_dir, run_dir / SETTINGS_DIR / params_dir.name)
    m.publish(keys.run(m.app), info)
    fakes, _ = fake_setup(params)
    ended = "error"
    with (run_dir / MOVES_FILE).open("a", encoding="utf-8") as moves:

        def record(step: StepRecord) -> None:
            moves.write(step.model_dump_json(exclude_none=True) + "\n")
            moves.flush()
            m.publish(keys.steps(m.app, m.name), step)

        executor = Executor(fakes.answer, record=record, clock=m.clock, stopping=m.stopping)
        m.ready("처음 쌓기 (가짜 셋)")
        try:
            report = executor.run(build_tower(params))
            ended = "built"
            m.stop_reason = (
                f"다 쌓았다: 놓기 {report.placed}, 다시 놓기 {report.replaced}, "
                f"잠금 {len(report.locks)}, 물음 {executor.asks}"
            )
        except Interrupted:
            ended = "shutdown"
        finally:
            _save(run_dir, info.model_copy(update={"ended": ended}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jenga_game", description="게임 모듈 (jenga 0003의 1, 2). 띄우개가 띄운다"
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="로봇, 세상, 인식을 프로세스 안에서 흉내 낸다 (지금은 이것만 된다)",
    )
    parser.add_argument(
        "--params", type=Path, default=Path("params"), help="값 파일 폴더 (기본: params)"
    )
    args = parser.parse_args(argv)
    if not args.fake:
        parser.error(
            "로봇과 인식을 버스로 묻는 길은 아직 없다 (0003의 9의 단계 5): --fake로 돌린다"
        )
    params = load_params(args.params / "jenga.toml")
    with Module.from_env() as m:
        return play(m, params, args.params)
