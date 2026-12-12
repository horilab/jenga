"""블록 하나 빼기 (12-13, 사용자 "할거면 하라고"): 톡 읽기와 정책의 그만두기를 건너뛰고 게임의 밀기 → 빼기 → 탑 위에
놓기를 실물에서 끝까지 돌린다. 어제오늘 실물 8판은 톡 읽기에서 그만둬 한 번도 빼기까지 가지 못했다.

둘러보기로 탑을 찾은 뒤 규칙이 허락하고 빼는 길이 있는 블록 가운데 가운데 블록, 맨 위층부터 차례로 (가름 시험 "쉬운
블록 세 수", Fable 검토 12-13: 통과는 탑이 선 채 둘 넘게 위에 놓기, 실패해도 스스로 지지 않고 다음 블록):
  1. 밀기 자세에서 지킴이 토막으로 미는 깊이까지 민다 (`_Game.push_out`, 지킴이에 걸리면 그 블록은 두고 다음 블록)
  2. 다 밀었으면 반대쪽에서 물어 뺀다 (`extract`)
  3. 탑 위에 놓는다 (`place`)

    uv run horilab-launch rnd/001-extract-first/extract-one.toml   # 실물 (사용자 곁, 시작 말 뒤)
"""

import argparse
import json
import shutil
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from horilab_msgs import Ask, StepRecord, Steps, ask
from horilab_robot import Blocked, Named, PathTo, Stopped, Unlocked, WaitUnlock
from horilab_runtime import Executor, Interrupted, Module, keys, repo_commit
from jenga_game.game import RobotMove, _Game
from jenga_game.module import (
    GAME_FILE,
    MOVES_FILE,
    PERCEPTION,
    RECORDER,
    SCENE_MARGIN_MM,
    WAIT_S,
    load_rule_sets,
)
from jenga_msgs import GameInfo, GameStart, PoseTable, StartGame
from jenga_skills import WAIT, LookFailed, go_wait
from jenga_tower import JengaParams, load_params
from jenga_tower.rules import Turn


def extract_one(g: _Game, notes: list[str], tries: int) -> Steps[None]:
    yield from ask(StartGame(rules=["normal@1"]), GameStart)
    yield from ask(WaitUnlock(), Unlocked)
    seen = yield from g.look_around()
    yield from g.accept(seen)
    g.turn = Turn("robot")
    g.move = RobotMove()
    g.report.robot_turns.append(g.move)
    g.must = g.pending = g.hand = None
    g.held = None
    g.retries = 0
    reachable = {k for k in g.reach.removable() if g.ways(*k)}
    legal = g.engine.candidates(g.turn, g.state, reachable)
    # 규칙이 허락하는 맨 위층 가운데 블록부터: 위에 얹힌 무게가 가벼워 헐거울 수 있다 (Fable 검토 12-13: 7층부터 밀다 탑이
    # 무너지기 직전까지 갔다)
    order = sorted(legal, key=lambda k: (k[1] != 0, -k[0]))
    notes.append(f"고를 수 있는 블록 {len(order)}개, 해 볼 차례 {order[:tries]}")
    for layer, index in order[:tries]:
        sign = g.ways(layer, index)[0][0]
        where = f"{layer}층 {index:+d} (미는 쪽 {sign:+d})"
        try:
            yield from g.push_out(layer, index, sign, must=False)
        except Stopped:
            raise
        except (Blocked, LookFailed, RuntimeError) as error:
            notes.append(f"{where} 밀기 막힘: {error}")
            yield from ask(PathTo(to=Named(name=WAIT)), object)
            continue
        if g.pending is None:
            notes.append(f"{where}: 지킴이에 걸려 두고 다음 블록")
            continue
        notes.append(f"{where}: 다 밀었다")
        try:
            yield from g.extract()
        except Stopped:
            raise
        except (Blocked, LookFailed, RuntimeError) as error:
            notes.append(f"{where} 빼기 막힘: {error}")
            g.pending = g.held = None
            yield from go_wait()
            continue
        if g.hand is None:
            # 스스로 지지 않고 다음 블록으로 (지는 건 무너질 때뿐)
            notes.append(f"{where}: 못 뺐다 ({g.report.result})")
            g.report.result = None
            yield from go_wait()
            continue
        notes.append(f"{where}: 뺐다")
        try:
            yield from g.place()
            notes.append(f"{where}: 탑 위에 놓았다")
        except Stopped:
            raise
        except Exception as error:
            notes.append(f"{where} 놓기: {type(error).__name__} {error}")
        break
    yield from go_wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, default=Path("params"))
    ap.add_argument("--poses", type=Path, default=Path("params") / "poses.json")
    ap.add_argument("--tries", type=int, default=5, help="밀어 볼 블록 수")
    args = ap.parse_args()
    params: JengaParams = load_params(args.params / "jenga.toml")
    from horibot_bus.robot import Robot

    from horilab_robot import Refused, TakeControl, Wake
    from horilab_robot.bus import BusRobot
    from jenga_game.real import RealAnswers, ScreenDefaults
    from jenga_skills import Reach

    with Module.from_env() as m:
        run_dir = m.run_dir
        if run_dir is None:
            m.health("error", "판 폴더가 없다: 띄우개로 띄운다")
            return 2
        for needed, why in [(RECORDER, "기록기"), (PERCEPTION, "보기 모듈")]:
            if not m.wait_alive(needed, WAIT_S):
                m.health("error", f"{why}가 없다")
                return 2
        rule_sets = load_rule_sets(args.params / "rules")
        table = PoseTable.model_validate_json(args.poses.read_text(encoding="utf-8"))
        info = GameInfo(
            app=m.app,
            name=run_dir.name,
            kind=m.run_kind or "real",
            started=datetime.now().astimezone().isoformat(timespec="seconds"),
            commits={"jenga": repo_commit(Path.cwd())},
        )
        (run_dir / GAME_FILE).write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")
        shutil.copytree(args.params, run_dir / "settings" / args.params.name)
        m.publish(keys.run(m.app), info)
        notes: list[str] = []
        ended = "error"
        with Robot(m.session, sender=m.name, robot="horibot") as robot:
            bot = BusRobot(robot, app=m.app, margin_mm=SCENE_MARGIN_MM)
            bot.answer(TakeControl())
            for name, q_deg in table.poses_deg.items():
                robot.pose_set(name, list(q_deg))
            try:
                bot.answer(Wake(to=Named(name=WAIT)))
            except Refused:
                bot.answer(PathTo(to=Named(name=WAIT)))
            reach = Reach.from_names(table.poses_deg)
            screen = ScreenDefaults(rules="normal@1", first="robot", now_ms=m.clock.now_ms)
            real = RealAnswers(m.session, m.app, bot, robot, table, params, screen)
            respond: Callable[[Ask], object] = real.answer
            g = _Game(params, rule_sets, reach)
            with (run_dir / MOVES_FILE).open("a", encoding="utf-8") as moves:

                def record(step: StepRecord) -> None:
                    moves.write(step.model_dump_json(exclude_none=True) + "\n")
                    moves.flush()
                    m.publish(keys.steps(m.app, m.name), step)

                executor = Executor(respond, record=record, clock=m.clock, stopping=m.stopping)
                m.ready("블록 하나 빼기")
                try:
                    executor.run(extract_one(g, notes, args.tries))
                    ended = "played"
                    m.stop_reason = f"끝: 물음 {executor.asks}"
                except Interrupted:
                    ended = "shutdown"
                except Exception as error:
                    notes.append(f"멈춤: {type(error).__name__} {error}")
                    raise
                finally:
                    (run_dir / "extract_one.json").write_text(
                        json.dumps(notes, ensure_ascii=False, indent=1), "utf-8"
                    )
                    info = info.model_copy(update={"ended": ended})
                    (run_dir / GAME_FILE).write_text(
                        info.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
