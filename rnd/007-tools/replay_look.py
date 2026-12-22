"""실물 판에서 받은 답(본 블록, 옮긴 자세, 끝점)을 지금 판 코드의 둘러보기에 그대로 넣는다 (갈래 007, 2026-12-22).

로봇 없이, 실물 카메라가 실제로 낸 읽기로 믿는 탑·밀 블록·놓을 자리가 어떻게 나오는지 본다. 뿌리 폴더에서 돌린다.

    uv run python -X utf8 build/wt/007-tools/rnd/007-tools/replay_look.py records/games/2026-12-13_*_real-*
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_place as tp  # pyright: ignore[reportMissingImports]

from horilab_msgs import run
from horilab_robot import Done, Moved, Posed, SceneSet, ToolPoses
from jenga_game.module import load_rule_sets
from jenga_msgs import Look, PlaceTower, PoseTable, Seen, TowerPlaced
from jenga_skills import Reach
from jenga_tower import load_params

HERE = Path(__file__).parent


@dataclass
class Heard:
    """실물 판의 첫 둘러보기에서 받은 답."""

    seen: dict[str, Seen]
    placed: TowerPlaced
    posed: Posed


def replies(path: Path) -> Heard | None:
    """판의 물음 기록(moves.jsonl)에서 첫 둘러보기의 답. 기록이 없거나, 다 보고 자세를 옮기지 못한 판이면 None이다."""
    if not path.exists():
        return None
    asks: dict[int, dict] = {}
    seen: dict[str, Seen] = {}
    placed: TowerPlaced | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["phase"] == "ask":
            asks[r["n"]] = r
            continue
        q = asks.get(r["n"], {})
        if r["type"] == "Seen" and q["body"].get("what") == "whole":
            seen.setdefault(q["body"]["view"], Seen.model_validate(r["body"]))
        elif r["type"] == "TowerPlaced":
            placed = TowerPlaced.model_validate(r["body"])
        elif r["type"] == "Posed" and placed is not None:
            return Heard(seen, placed, Posed.model_validate(r["body"]))
    return None


def play_of(heard: Heard, params_dir: Path) -> tuple[tp.ToolGame, pt.Play]:
    """실물 답으로 둘러본 뒤의 게임."""
    table = PoseTable.model_validate_json((params_dir / "poses.json").read_text(encoding="utf-8"))
    params = tp.real_params(load_params(params_dir / "jenga.toml"))
    g = tp.ToolGame(
        tp.grip_at(params, pt.GRIP_FROM_END_MM[0]),
        load_rule_sets(params_dir / "rules"),
        Reach.from_names(table.poses_deg),
    )

    def answer(q: object) -> object:
        if isinstance(q, Look):
            return heard.seen[q.view]
        if isinstance(q, PlaceTower):
            return heard.placed
        if isinstance(q, ToolPoses):
            return heard.posed
        return Done() if isinstance(q, SceneSet) else Moved()

    seen = run(g.look_around(), answer)
    run(g.accept(seen), answer)
    tool = pt.ToolArm.__new__(pt.ToolArm)
    tool.table = json.loads((HERE / "tool_poses.json").read_text(encoding="utf-8"))["poses"]
    play = pt.Play(g, tool, lambda steps: run(steps, answer))
    play.new_turn()
    return g, play


def main(folders: list[str]) -> None:
    for folder in folders:
        heard = replies(Path(folder) / "moves.jsonl")
        if heard is None:
            print(f"{Path(folder).name}: 둘러보기를 마치지 못한 판")
            continue
        g, play = play_of(heard, Path("params"))
        place = np.round(np.array(g.p.tower.center) * 1e3, 1).tolist()
        turn = math.degrees(g.p.tower.yaw)
        print(f"{Path(folder).name}: 탑 {place} mm, {turn:.2f}°, 위에 {len(g.state.top)}개")
        for layer, index, sign in play.candidates():
            T = g.believed((layer, index))
            assert T is not None
            for s, eta in g.ways(layer, index):
                if s != sign:
                    continue
                held = g.expected_held(layer, index, s, eta, T)
                spots = [
                    f"{spot.layer}층 {spot.index:+d} 여유 {spot.margin * 1e3:.1f}"
                    for spot, _ in list(g.place_options(held, eta))[:3]
                ]
                print(f"  {layer}층 {index:+d} 무는 쪽 {eta:+d} → {', '.join(spots)}")


if __name__ == "__main__":
    main(sys.argv[1:])
