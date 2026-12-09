"""게임 모듈 (0003의 1, 2): 띄우개가 `python -m jenga_game`으로 띄운다.

로봇 길은 셋이다 (`--robot`):
- fake: 가짜 셋. 로봇, 세상, 인식, 사람, 화면을 프로세스 안에서 흉내 낸다.
- sim: 시뮬레이션 길 (0003의 9의 걸음 3, `jenga_game.sim`). 움직임은 버스로 시뮬레이션 로봇 모듈에 보내고, 블록과 닿음,
  인식(참값 + 흩어짐), 사람은 프로세스 안의 블록 세상이 흉내 낸다.
- bus: 실물. 로봇은 버스 어댑터, 인식은 인식 모듈(`<응용>/perception/look`)에 버스로 묻는다. 사람은 실물이다.
정책은 늘 정책 실행기에 버스로 묻는다. sim과 bus는 뜰 때 조종권을 받고, 자세 표(`--poses`)를 로봇 모듈에 넣고, 장면을
비우고, 대기 자세로 일어난다. 처음 쌓기부터 판이 끝날 때까지가 한 판이다 (0003의 6). `--until built`면 처음 쌓기에서
끝낸다 (걸음 3의 시뮬레이션 판). 화면은 백엔드와 같이 더한다.

판 폴더 (0003의 6): game.json(판 정보), settings/(값 파일 복사), moves.jsonl(물음마다 앞뒤 기록). bus/는 기록기가 쓴다.
기록기나 정책 실행기가 없으면 수를 두지 않는다.
"""

import argparse
import shutil
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from horibot_bus.robot import Robot
from pydantic import BaseModel

from horilab_msgs import Ask, RunKind, StepRecord
from horilab_robot import Named, TakeControl, Wake
from horilab_robot.bus import BusRobot
from horilab_runner import PolicyError, ask, served
from horilab_runtime import BusClock, Clock, Executor, Interrupted, Module, keys, repo_commit
from jenga_game.fake import PICK_AREA_FULL, FakeHuman, GameFakes
from jenga_game.game import WINNER, play_game
from jenga_game.sim import SimRobot
from jenga_game.stacking import build_tower
from jenga_msgs import (
    GameInfo,
    GameStart,
    JudgeAnswer,
    JudgeRequest,
    Look,
    PoseTable,
    RulesUsed,
    Seen,
    SelectAnswer,
    SelectRequest,
    Side,
    SkillAnswer,
    SkillRequest,
)
from jenga_skills import WAIT
from jenga_skills.fake import FakePerception, Fakes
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
MARGIN_MM = 3.0
"""장면 물체의 여유 [mm] (로봇 설정의 margin_mm와 같다, 2026-12-09 밤 판 도구)"""
LOOK_S = 30.0
"""인식 모듈의 답을 기다리는 상한 [s]: 팔이 가라앉기를 기다리고 버티기 한 번을 받는다"""
Answer = Callable[[Ask], object]


class LookError(RuntimeError):
    """인식 모듈이 보지 못했다."""


def ask_look(m: Module, look: Look, timeout_s: float = LOOK_S) -> Seen:
    """인식 모듈에 보라를 묻는다 (0003의 4). 답이 없거나 거절하면 `LookError`다."""
    replies = m.session.get(
        keys.perception(m.app), payload=look.model_dump_json(), timeout=timeout_s
    )
    for reply in replies:
        if reply.ok is not None:
            return Seen.model_validate_json(reply.ok.payload.to_bytes())
        raise LookError(reply.err.payload.to_string() if reply.err is not None else "답이 틀렸다")
    raise LookError(f"인식 모듈이 {timeout_s:g}초 안에 답하지 않았다")


def bus_robot(m: Module, poses: Path, robot_name: str) -> tuple[Robot, BusRobot]:
    """로봇 모듈에 붙어 조종권을 받고, 자세 표를 넣고, 장면을 비우고, 대기 자세로 일어난다."""
    robot = Robot(m.session, sender=m.name, robot=robot_name)
    robot.info()
    adapter = BusRobot(robot, app=m.app, margin_mm=MARGIN_MM)
    adapter.answer(TakeControl())
    table = PoseTable.model_validate_json(poses.read_text(encoding="utf-8"))
    for name, q in table.poses_deg.items():
        robot.pose_set(name, list(q))
    robot.scene_clear()
    adapter.answer(Wake(to=Named(name=WAIT)))
    return robot, adapter


def robot_answer(
    m: Module, params: JengaParams, args: argparse.Namespace, seed: int
) -> tuple[Answer, Robot | None]:
    """로봇·세상·인식 쪽의 답 (sim, bus)."""
    robot, adapter = bus_robot(m, args.poses, args.robot_name)
    if args.robot == "bus":

        def real(q: Ask) -> object:
            return ask_look(m, q) if isinstance(q, Look) else adapter.answer(q)

        return real, robot
    fakes = Fakes(params)
    fakes.world.fill_pick_area(PICK_AREA_FULL)
    human = FakeHuman(fakes, supply=params.tower.layers * 3 - PICK_AREA_FULL, seed=seed)

    def bus_ms() -> int:
        return robot.clock_ms or 0

    perception = FakePerception(
        fakes.world, clock=lambda: bus_ms() / 1000, noise=params.sim, seed=seed
    )
    sim = SimRobot(adapter, fakes.world, human=human, perception=perception, clock=bus_ms)
    return sim.answer, robot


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


def play(
    m: Module,
    params: JengaParams,
    params_dir: Path,
    args: argparse.Namespace,
    *,
    rules_label: str,
    first: Side,
) -> int:
    """처음 쌓기와 판 하나를 돈다 (`--until built`면 처음 쌓기까지). 돌려주는 값은 종료 코드다."""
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
    world: Answer
    if args.robot == "fake":
        fakes = GameFakes(
            params, rules=rule_sets[rules_label], first=first, seed=listing.seed, built=False
        )
        world = fakes.answer
        reach = fakes.reach
    else:
        world, _ = robot_answer(m, params, args, listing.seed)
        reach = None

    def answer(q: Ask) -> object:
        nonlocal info
        route = POLICIES.get(type(q))
        if route is not None:
            name, kind = route
            return ask(m.session, m.app, name, q, kind)
        reply = world(q)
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

        # 수 기록의 시각: sim·bus는 버스 시각 (시뮬레이션은 시뮬레이션 시각: 빠른 박자에서도 움직임의 참 시간이 든다)
        clock: Clock = m.clock if args.robot == "fake" else BusClock(m.session)
        executor = Executor(answer, record=record, clock=clock, stopping=m.stopping)
        m.ready(f"처음 쌓기와 판 ({args.robot})")
        try:
            stacked = executor.run(build_tower(params))
            if args.until == "built" or reach is None:
                ended = "built"
                m.stop_reason = (
                    f"처음 쌓기를 마쳤다: 블록 {stacked.placed}개, 다시 놓기 {stacked.replaced}, "
                    f"시도 {stacked.attempts}, 물음 {executor.asks}"
                )
                return 0
            report = executor.run(play_game(params, rule_sets, reach))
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
        help="--robot fake와 같다 (옛 묶음 파일)",
    )
    parser.add_argument(
        "--robot",
        choices=["fake", "sim", "bus"],
        default=None,
        help="로봇 길: fake(가짜 셋), sim(시뮬레이션 로봇 모듈 + 블록 세상), bus(실물)",
    )
    parser.add_argument("--poses", type=Path, help="sim·bus: 로봇 모듈에 넣을 자세 표 (PoseTable)")
    parser.add_argument("--robot-name", default="horibot", help="sim·bus: 로봇 이름 (기본 horibot)")
    parser.add_argument(
        "--until",
        choices=["game", "built"],
        default="game",
        help="built면 처음 쌓기에서 끝낸다 (걸음 3의 시뮬레이션 판)",
    )
    parser.add_argument("--layers", type=int, help="쌓을 층 수 (값 파일의 [tower] layers 대신)")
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
    args.robot = args.robot or ("fake" if args.fake else None)
    if args.robot is None:
        parser.error("--robot fake|sim|bus를 고른다")
    if args.robot != "fake" and args.poses is None:
        parser.error("sim과 bus는 자세 표(--poses)가 있어야 한다")
    params = load_params(args.params / "jenga.toml")
    if args.layers is not None:
        params = replace(params, tower=replace(params.tower, layers=args.layers))
    first: Side = "human" if args.first == "human" else "robot"
    with Module.from_env() as m:
        return play(m, params, args.params, args, rules_label=args.rules, first=first)
