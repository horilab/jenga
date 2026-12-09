"""장면 재생 (0003의 9의 걸음 2의 끝 1·2): 2026-12-08 쌓기 판의 기록을 일어난 차례대로 장면과 판단에 다시 넣는다.

- 먼 보기(`see`)는 판 중 인식이 낸 블록(`see/<이름>.json`)을 장면에 넣는다 (집는 자리 상자 안에서 안 보인 블록은 있음
  믿음을 줄인다).
- 가까운 보기(`near`) 하나가 시도 하나다 (그 블록을 보고 집으려 함). 그 앞에서 판단에 "지금 무엇을 할지"를 묻고, 그 뒤에
  판 중 결과를 넣는다: 보기가 거절됐으면 실패(블록 없음은 not_found, 홈 경고는 groove_weak), 집기 결과(`stack`)가
  못 잡음이면 실패(missed)이고 블록에 닿은 것으로, 잡았으면 그 블록을 빼고 놓은 자리에 넣는다.
- 과녁은 쌓기 순서 도구의 판 기록(horibot `build/stack-2026-12-08/*.log`)에서 쓴 차례대로 읽는다: 판을 다시 띄울 때마다
  시도 이름이 겹쳐, 이름마다 마지막 것만 남기면 앞 시도의 과녁을 잃는다.
- 잰다: 판 중 도구가 같은 장면에서 이미 실패한 시도를 다시 한 수와, 같은 때 판단이 맨 앞에 둔 시도가 그런 것인 수(0이어야
  한다), 판단이 대신 고른 것, 기댄 블록과 그 받침.

판단은 정책 0판(`params/policies/judge-0.toml`)이고 난수 씨앗은 0이다. 목표 자리는 고르기에 쓰지 않아 1층 가운데로 둔다.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from horilab_msgs import Pose
from horilab_policy import decide, load_spec, make_policy, seeded
from jenga_msgs import Block, JudgeAnswer, JudgeRequest, Seen, Slot, Tried
from jenga_policy.judge import situation
from jenga_replay.records import HOLD_LINE, TARGET_LINE, Records, Target
from jenga_scene import Scene, fingerprint, same_scene
from jenga_tower.params import load_params

JENGA = Path(__file__).resolve().parents[4]
PICK_VIEW = "jenga/보기/집는자리"
GOAL = Slot(layer=1, index=0)


def _t_ms(at: str) -> int:
    return int(datetime.fromisoformat(at).timestamp() * 1000)


def _events(day: Path) -> list[dict[str, Any]]:
    rows = []
    for line in (day / "log.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return sorted(rows, key=lambda r: r.get("at", ""))


def targets_in_order(folder: Path) -> dict[str, deque[Target]]:
    """가까운 보기 버티기 이름마다 그 앞의 과녁을 쓴 차례대로 (`records.log_targets`와 같은 줄 읽기, 다 남긴다)."""
    out: dict[str, deque[Target]] = defaultdict(deque)
    current: Target | None = None
    for log in sorted(folder.glob("*.log"), key=lambda f: f.stat().st_mtime):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            found = TARGET_LINE.search(line)
            if found:
                current = Target(
                    (float(found.group(1)), float(found.group(2))), float(found.group(4))
                )
            held = HOLD_LINE.match(line)
            if held and current is not None and re.search(r"-n\d+$", held.group(1)):
                out[held.group(1)].append(current)
    return out


def _seen(see: dict[str, Any], t_ms: int) -> Seen:
    blocks = []
    for b in see.get("blocks", []):
        T = np.eye(4)
        T[:3, :3] = np.asarray(b["R"], float)
        T[:3, 3] = np.asarray(b["center_mm"], float) / 1000.0
        blocks.append(Block(pose=Pose.from_matrix(T), confidence=float(b.get("confidence", 1.0))))
    return Seen(t_ms=t_ms, blocks=blocks)


def _nearest(scene: Scene, xy_mm: tuple[float, float], within_mm: float = 25.0) -> int | None:
    best = None
    for b in scene.blocks.values():
        d = float(np.linalg.norm(b.xy_mm() - np.asarray(xy_mm)))
        if d <= within_mm and (best is None or d < best[0]):
            best = (d, b.id)
    return None if best is None else best[1]


def run_scene(rec: Records, out: Path) -> dict[str, Any]:
    day = rec.day("2026-12-08")
    params = load_params(JENGA / "params" / "jenga.toml")
    judge = make_policy(load_spec(JENGA / "params" / "policies" / "judge-0.toml"))
    rng = seeded(0, "judge")
    targets = targets_in_order(rec.root.parent / "build" / "stack-2026-12-08")
    region = (
        np.array([params.pick.x[0], params.pick.y[0]]),
        np.array([params.pick.x[1], params.pick.y[1]]),
    )
    scene = Scene(params)
    tried: list[Tried] = []
    rows: list[dict[str, Any]] = []
    attempt_block: dict[str, int] = {}
    n = 0
    for e in _events(day):
        kind, t_ms = e["kind"], _t_ms(e["at"])
        if kind == "see":
            path = day / "see" / f"{e['name']}.json"
            if path.exists():
                fix = scene.add_view(
                    _seen(json.loads(path.read_text(encoding="utf-8")), t_ms), region
                )
                # 본 것도 시도다: 판단이 "이 장면을 이 자리에서 이미 봤다"를 안다
                tried.append(
                    Tried(
                        key=f"view:{PICK_VIEW}",
                        fingerprint=fingerprint(scene.state(), None),
                        situation="",
                        ok=True,
                        outcome="seen",
                        t_ms=t_ms,
                    )
                )
                rows.append(
                    {
                        "at": e["at"][11:],
                        "what": f"먼 보기 {e['name']}",
                        "fix": fix.ok,
                        "pairs": fix.pairs,
                    }
                )
            continue
        if kind == "near":
            name = e["name"]
            queue = targets.get(name)
            target = queue.popleft() if queue else None
            block = None if target is None else _nearest(scene, target.xy_mm)
            if block is None:
                rows.append(
                    {
                        "at": e["at"][11:],
                        "what": f"가까운 보기 {name}",
                        "note": "과녁 블록을 장면에서 못 찾음",
                    }
                )
                continue
            attempt_block[name.rsplit("-", 1)[0]] = block
            state = scene.state()
            key, fp = f"pick:{block}", fingerprint(state, block)
            repeat = any(t.key == key and not t.ok and same_scene(t.fingerprint, fp) for t in tried)
            request = JudgeRequest(
                goal=GOAL,
                scene=state,
                tried=list(tried),
                pickable=[b.id for b in state.blocks if b.shape in ("up", "leaning")],
                views=[PICK_VIEW],
            )
            n += 1
            answer, _ = decide(judge, request, rng, n)
            assert isinstance(answer, JudgeAnswer)
            top = answer.ranked[0]
            top_repeat = top.kind == "pick_place" and any(
                t.key == top.key and not t.ok and same_scene(t.fingerprint, top.fingerprint)
                for t in tried
            )
            rows.append(
                {
                    "at": e["at"][11:],
                    "what": f"가까운 보기 {name}",
                    "block": block,
                    "repeat": repeat,
                    "judge": top.key,
                    "judge_repeat": top_repeat,
                    "cannot": answer.cannot,
                    "reasons": answer.reasons,
                    "why": top.why,
                }
            )
            blk = next(b for b in state.blocks if b.id == block)
            if "warnings" in e and "tip_to_groove_mm" not in e:
                outcome = "not_found" if "no_block" in e["warnings"] else "groove_weak"
                tried.append(
                    Tried(
                        key=key,
                        fingerprint=fp,
                        situation=situation(blk),
                        ok=False,
                        outcome=outcome,
                        t_ms=t_ms,
                    )
                )
            continue
        if kind == "stack":
            attempt = e["name"]
            block = attempt_block.get(attempt)
            if block is None or block not in scene.blocks:
                continue
            state = scene.state()
            blk = next(b for b in state.blocks if b.id == block)
            fp = fingerprint(state, block)
            if e.get("grasp") is None:
                tried.append(
                    Tried(
                        key=f"pick:{block}",
                        fingerprint=fp,
                        situation=situation(blk),
                        ok=False,
                        outcome="missed",
                        t_ms=t_ms,
                    )
                )
                scene.touch([block])
                rows.append(
                    {"at": e["at"][11:], "what": f"집기 {attempt}", "block": block, "ok": False}
                )
            else:
                tried.append(
                    Tried(
                        key=f"pick:{block}",
                        fingerprint=fp,
                        situation=situation(blk),
                        ok=True,
                        outcome="placed",
                        t_ms=t_ms,
                    )
                )
                slot = e["slot"]
                T = np.eye(4)
                T[:3, :3] = np.asarray(slot["R"], float)
                T[:3, 3] = np.asarray(slot["center_mm"], float) / 1000.0
                scene.remove(block)
                scene.place(
                    T, t_ms, Slot.model_validate({"layer": slot["layer"], "index": slot["side"]})
                )
                rows.append(
                    {"at": e["at"][11:], "what": f"집기 {attempt}", "block": block, "ok": True}
                )
    final = scene.state()
    leaning = [
        {"id": b.id, "on": b.on, "xy_mm": [round(v, 1) for v in b.pose.xyz_mm[:2]]}
        for b in final.blocks
        if b.shape == "leaning"
    ]
    near_rows = [r for r in rows if "repeat" in r]
    summary = {
        "decisions": len(near_rows),
        "tool_repeats": sum(r["repeat"] for r in near_rows),
        "judge_repeats": sum(r["judge_repeat"] for r in near_rows),
        "judge_cannot": sum(r["cannot"] for r in near_rows),
        "views": final.views,
        "fixed_views": final.fixed,
        "blocks_left": len([b for b in final.blocks if b.slot is None]),
        "leaning_at_end": leaning,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.json").write_text(
        json.dumps(
            {"summary": summary, "rows": rows, "final": final.model_dump(mode="json")},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    lines = [
        f"- 가까운 보기(시도) {summary['decisions']}번, 판 중 도구가 같은 장면에서 이미 실패한 시도를 다시 한 것 "
        f"{summary['tool_repeats']}번, 같은 때 판단이 맨 앞에 둔 시도가 그런 것 {summary['judge_repeats']}번, "
        f'판단이 "못 한다"를 낸 때 {summary["judge_cannot"]}번',
        f"- 먼 보기 {summary['views']}번 가운데 3자유도 고침이 풀린 것 {summary['fixed_views']}번",
        "",
        "| 때 | 일 | 블록 | 도구가 되풀이 | 판단의 맨 앞 | 못 한다 | 판단의 까닭 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "repeat" in r:
            lines.append(
                f"| {r['at']} | {r['what']} | {r['block']} | {'예' if r['repeat'] else ''} | {r['judge']} | "
                f"{'예' if r['cannot'] else ''} | {'; '.join(r['reasons']) or r['why']} |"
            )
        else:
            note = r.get("note") or (
                f"고침 {'풀림' if r.get('fix') else '없음'} (짝 {r.get('pairs')})"
                if "fix" in r
                else ("잡음" if r.get("ok") else "못 잡음")
            )
            lines.append(f"| {r['at']} | {r['what']} | {r.get('block', '')} | | | | {note} |")
    (out / "scene.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:2]))
    return summary
