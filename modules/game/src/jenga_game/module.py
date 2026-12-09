"""게임 모듈 (0003의 1, 2): 띄우개가 `python -m jenga_game`으로 띄운다.

지금은 가짜 셋으로만 돈다 (`--fake`): 로봇, 세상, 인식, 사람, 화면을 프로세스 안에서 흉내 내고, 정책은 정책 실행기에
버스로 묻는다. 처음 쌓기부터 판이 끝날 때까지가 한 판이다 (0003의 6). 로봇과 인식을 버스로 묻는 길은 버스 어댑터와 같이
(0003의 9의 단계 5), 화면은 백엔드와 같이 더한다.

판 폴더 (0003의 6): game.json(판 정보), settings/(값 파일 복사), moves.jsonl(물음마다 앞뒤 기록). bus/는 기록기가 쓴다.
기록기나 정책 실행기가 없으면 수를 두지 않는다.
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from horilab_msgs import Ask, RunKind, StepRecord
from horilab_runner import PolicyError, ask, served
from horilab_runtime import Executor, Interrupted, Module, keys, repo_commit
from jenga_game.fake import GameFakes
from jenga_game.game import WINNER, play_game
from jenga_game.stacking import build_tower
from jenga_msgs import (
    GameInfo,
    GameStart,
    JudgeAnswer,
    JudgeRequest,
    RulesUsed,
    SelectAnswer,
    SelectRequest,
    Side,
    SkillAnswer,
    SkillRequest,
)
from jenga_tower import JengaParams, RuleError, RuleSet, load_params, load_rules

RECORDER = "recorder"
"""기록기의 모듈 이름 (묶음 파일)"""
RUNNER = "runner"
"""정책 실행기의 모듈 이름 (묶음 파일)"""
WAIT_S = 10.0
GAME_FILE = "game.json"
MOVES_FILE = "moves.jsonl"
SETTINGS_DIR = "settings"
POLICIES: dict[type[Ask], tuple[str, type[BaseModel]]] = {
    SelectRequest: ("select", SelectAnswer),
    SkillRequest: ("skill", SkillAnswer),
    JudgeRequest: ("judge", JudgeAnswer),
}
"""게임이 묻는 정책: 물음 타입 → (정책 이름, 답 타입)"""


def load_rule_sets(folder: Path) -> dict[str, RuleSet]:
    """고를 수 있는 규칙 묶음 (이름과 판 → 묶음): 엔진이 읽는 것만 (0004의 6)."""
    out: dict[str, RuleSet] = {}
    for path in sorted(folder.glob("*.toml")):
        try:
            rules = load_rules(path)
        except RuleError:
            continue
        out[rules.label] = rules
    return out


def _save(run_dir: Path, info: GameInfo) -> None:
    (run_dir / GAME_FILE).write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")


def play(m: Module, params: JengaParams, params_dir: Path, *, rules_label: str, first: Side) -> int:
    """가짜 셋으로 처음 쌓기와 판 하나를 돈다. 돌려주는 값은 종료 코드다."""
    run_dir = m.run_dir
    if run_dir is None:
        m.health("error", "판 폴더가 없다: 띄우개로 띄운다")
        return 2
    for needed, why in ((RECORDER, "기록기"), (RUNNER, "정책 실행기")):
        if not m.wait_alive(needed, WAIT_S):
            m.health("error", f"{why}가 없어 수를 두지 않는다 (0003의 5, 6)")
            return 2
    try:
        listing = served(m.session, m.app)
    except PolicyError as error:
        m.health("error", str(error))
        return 2
    missing = {name for name, _ in POLICIES.values()} - {s.name for s in listing.specs}
    if missing:
        m.health("error", f"정책 실행기에 없는 정책이다: {sorted(missing)}")
        return 2
    rule_sets = load_rule_sets(params_dir / "rules")
    if rules_label not in rule_sets:
        m.health("error", f"고를 수 없는 규칙 묶음이다: {rules_label} ({sorted(rule_sets)})")
        return 2

    kind: RunKind = "fake" if m.run_kind is None else m.run_kind
    info = GameInfo(
        app=m.app,
        name=run_dir.name,
        kind=kind,
        started=datetime.now().astimezone().isoformat(timespec="seconds"),
        commits={"jenga": repo_commit(Path.cwd())},
        seed=listing.seed,
        policies={s.name: s.version for s in listing.specs},
    )
    _save(run_dir, info)
    shutil.copytree(params_dir, run_dir / SETTINGS_DIR / params_dir.name)
    m.publish(keys.run(m.app), info)
    fakes = GameFakes(
        params, rules=rule_sets[rules_label], first=first, seed=listing.seed, built=False
    )

    def answer(q: Ask) -> object:
        nonlocal info
        route = POLICIES.get(type(q))
        if route is not None:
            name, kind = route
            return ask(m.session, m.app, name, q, kind)
        reply = fakes.answer(q)
        if isinstance(reply, GameStart):
            rules = rule_sets[reply.rules]
            used = RulesUsed(
                label=rules.label, fingerprint=rules.fingerprint(), values=rules.values()
            )
            info = info.model_copy(update={"rules": used, "first": reply.first})
            _save(run_dir, info)
        return reply

    ended = "error"
    with (run_dir / MOVES_FILE).open("a", encoding="utf-8") as moves:

        def record(step: StepRecord) -> None:
            moves.write(step.model_dump_json(exclude_none=True) + "\n")
            moves.flush()
            m.publish(keys.steps(m.app, m.name), step)

        executor = Executor(answer, record=record, clock=m.clock, stopping=m.stopping)
        m.ready("처음 쌓기와 판 (가짜 셋)")
        try:
            executor.run(build_tower(params))
            report = executor.run(play_game(params, rule_sets, fakes.reach))
            result = report.result
            assert result is not None
            info = info.model_copy(update={"result": result})
            ended = "played"
            m.stop_reason = (
                f"판이 끝났다: {WINNER[result.loser]} 이김 ({result.reason}), "
                f"로봇 차례 {len(report.robot_turns)}, 물음 {executor.asks}"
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
        help="로봇, 세상, 인식, 사람, 화면을 프로세스 안에서 흉내 낸다 (지금은 이것만 된다)",
    )
    parser.add_argument(
        "--params", type=Path, default=Path("params"), help="값 파일 폴더 (기본: params)"
    )
    parser.add_argument(
        "--rules", default="normal@1", help="가짜 화면이 고르는 규칙 묶음 (기본: normal@1)"
    )
    parser.add_argument(
        "--first",
        choices=["robot", "human"],
        default="robot",
        help="가짜 화면이 고르는 먼저 두는 쪽 (기본: robot)",
    )
    args = parser.parse_args(argv)
    if not args.fake:
        parser.error(
            "로봇과 인식을 버스로 묻는 길은 아직 없다 (0003의 9의 단계 5): --fake로 돌린다"
        )
    params = load_params(args.params / "jenga.toml")
    first: Side = "human" if args.first == "human" else "robot"
    with Module.from_env() as m:
        return play(m, params, args.params, rules_label=args.rules, first=first)
