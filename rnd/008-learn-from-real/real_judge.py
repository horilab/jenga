"""실물 판 프로그램의 밀기에서, 이어 밀지·그만둘지·물지와 걸음 폭을 배운 값 망이 고르게 하는 연결 (갈래 008).

판 프로그램(갈래 007 `push_tower.py`)은 걸음마다 `tower_feel.Judge.add(PushStep)`으로 판정을 받고 `Judge.next_mm`으로 다음 걸음의
폭을 받는다. 여기의 `learned_judge`가 만드는 것은 그 `Judge`를 이은 것이다: 닿은 자리와 걸음 기록은 그대로 두고, 판정만 배운 값
망(`senses.QPolicy`)에서 낸다.

- 넣는 숫자는 트윈에서 배울 때와 같은 일곱이다 (`senses.READ`: 보낸 깊이, 팔 셈으로 간 깊이, 휨, 블록·위층·옆 블록·아래층이 간 양).
- 고른 손짓 → 판정: 1 mm 밀기와 4 mm 밀기는 "go"와 그 폭, 물기는 "out"(판 프로그램이 이어서 문다), 그만두기는 "dragged"(그 블록은
  다시 밀지도 빼지도 않는다)이고 곁에 묻지 않는다.
- 위험과 눈의 판정은 규칙 그대로 먼저다: 탑이 통째로 밀림(slid), 닿지 않음(missed), 안 보임(blind), 끝까지 밀림(out).
- torch를 쓰지 않는다: 판이 도는 길에는 numpy와 모델 파일뿐이다.
- 톡 쳐 보기(`tap_judge`, 판 프로그램의 `--tap`): 블록을 밀기 전에 닿은 뒤 두 걸음만 밀어 보고 물러나, 그 자리의 읽기에서 값
  망이 "더 밀어 갈 때"에 매긴 값을 낸다. 판 프로그램이 그 값이 높은 블록부터 민다 (트윈의 `extract.py --who "tap|…"`과 같은 일).

판 프로그램에는 끼우는 자리만 있다 (`push_tower.py --learned <이 폴더> <q.npz>`. 주지 않으면 규칙 그대로다). 실물 판에 쓰는 것은
실물에서 로봇이 하는 일이 달라지므로 사용자와 정한 뒤다. 기록 시험:

    python real_judge.py replay <갈래 007 폴더> <q.npz> <판 폴더...>

실물 판의 밀기를 다음 바퀴의 학습 기록으로 (`extract_fit.py fit --real <파일>`이 읽는다):

    python real_judge.py tries <판 폴더...> --out <real_tries.json> [--fell <판 이름에 든 글>/<층>/<자리>] [--cut <판 이름에 든 글>]

실물 걸음 기록(`tool/steps.jsonl`)을 판 프로그램이 부르는 차례 그대로 넣어, 걸음마다 배운 값 망이 무엇을 고르는지 본다. 기록보다 먼저
그만두거나 물면 거기서 끝이고, 기록이 끝날 때까지 밀기를 고르면 "기록 끝까지 밀기"다 (그 뒤는 기록에 없다).
"""

import argparse
import itertools
import json
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np
import senses as sn

PUSH1, PUSH4, GRIP, LEAVE = 0, 1, 2, 3
"""`extract.py`의 손짓 번호 (밀기 단계에서 고를 수 있는 넷)"""
ACTIONS = 9
SENT_MOST_MM = 43.0
GRIP_FROM_MM = 16.0
"""`extract.py`의 같은 이름: 고를 수 있는 손짓을 트윈과 같게 막는다"""
SAFETY = ("slid", "missed", "blind", "out")
"""규칙의 판정 가운데 그대로 따르는 것"""
STEP_SPLIT_MM = 2.5
"""실물 걸음 폭을 손짓으로 옮기는 경계: 이보다 좁으면 1 mm 밀기, 넓으면 4 mm 밀기 (12-23 실물 걸음은 1.0, 1.44, 3.5, 4.0 mm였다)"""


def mask_of(sent: float, block: float | None) -> int:
    """그 걸음에서 고를 수 있는 손짓을 `extract.py`의 꼴(비트)로. `learned_judge`가 판 중에 막는 것과 같다."""
    m = 1 << LEAVE
    if sent + 1.0 <= SENT_MOST_MM:
        m |= 1 << PUSH1
    if sent + 4.0 <= SENT_MOST_MM:
        m |= 1 << PUSH4
    if block is not None and block >= GRIP_FROM_MM:
        m |= 1 << GRIP
    return m


def tries_of(
    game: Path, fell: Collection[tuple[int, int]] = (), cut: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """실물 판 하나의 밀기들을 값 망이 배우는 꼴의 시도로 바꾼다 (바꾼 시도들, 뺀 밀기와 그 까닭).

    - 걸음마다의 읽기는 `learned_judge`가 판 중에 값 망에 넣는 것과 같다 (잰 그대로).
    - 손짓: 다음 걸음의 폭이 1 mm 밀기나 4 mm 밀기이고, 마지막은 실물의 판정이다 (끝까지 밀림 → 물기, 끌림 → 그만두기).
    - 끝: 그만두기는 "left". 물기는 그 블록이 빼낸 목록에 있으면 "out", fell(층, 자리)에 적어 주면 "fell", 둘 다 아니면 "let-go"다.
      당기다가 탑이 무너진 것은 판 기록에 없어 사람이 적어 준다 (기록의 fell은 탑 위에 놓았다가 떨어진 블록이다).
      물기 뒤(당기기)는 실물에서 판 프로그램이 했다: 물기에서 시도가 끝난 것으로 치고 그 끝만 가져온다.
    - cut이면 물기에서 자른다 ("cut"): 물기 뒤의 끝은 그때의 당기기 프로그램이 낸 것이라, 그 프로그램이 바뀐 뒤에는 밀기 걸음만 쓴다
      (손짓이 읽기보다 하나 적다: 마지막 읽기는 다음 걸음의 값을 이어 받는 자리다).
    - 규칙이 위험이나 눈 때문에 끝낸 밀기(탑이 통째로 밀림, 안 닿음, 안 보임)는 고른 것이 아니라서 뺀다.
    - 톡 쳐 본 것("tapped"로 끝난 밀기)은 짧은 시도로 옮긴다: 밀기 걸음들 뒤에 그만두기, 끝은 "left", 누가는 "real-tap"이다.
      그만둔 것은 정책이 고른 것이 아니라 톡의 차례라서 따로 적는다 (`tap`).
    - 밀다가 탑이 무너진 밀기(fell에 있는데 물기나 그만두기로 끝나지 않았다)는 마지막 밀기 걸음이 끝이다 ("fell"): 마지막 줄은
      무너진 뒤에 읽은 것이라 버리고, 그 앞 걸음의 밀기가 무너뜨린 손짓이다.
    """
    rows = [
        json.loads(s)
        for s in (game / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    result = json.loads((game / "tool/summary.json").read_text(encoding="utf-8")).get("result", {})
    r = sn.READ.index
    first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
    tries: list[dict[str, Any]] = []
    skipped: list[str] = []
    for a, b in itertools.pairwise(first):
        part = rows[a:b]
        layer, index = int(part[0]["layer"]), int(part[0]["index"])
        name = f"{layer}층 {index:+d}"
        verdict = part[-1]["verdict"]
        tap = verdict == "tapped"
        toppled = (
            verdict not in ("out", "dragged", "tapped") and (layer, index) in fell and len(part) > 1
        )
        if verdict not in ("out", "dragged", "tapped") and not toppled:
            skipped.append(f"{game.name} {name}: {verdict}")
            continue
        reads, actions, masks = [], [], []
        for i, row in enumerate(part):
            read = [float("nan")] * len(sn.READ)
            read[r("phase")] = float(sn.PUSHING)
            read[r("sent")] = float(row["sent_mm"])
            for col in ("at", "flex", "block", "above", "beside", "below"):
                v = row.get(f"{col}_mm")
                read[r(col)] = float("nan") if v is None else float(v)
            reads.append(read)
            if i + 1 < len(part):
                wide = part[i + 1]["sent_mm"] - row["sent_mm"] >= STEP_SPLIT_MM
                act = PUSH4 if wide else PUSH1
            else:
                act = GRIP if verdict == "out" else LEAVE
            actions.append(act)
            masks.append(mask_of(float(row["sent_mm"]), row.get("block_mm")) | 1 << act)
        if toppled:
            end = "fell"
            reads, actions, masks = reads[:-1], actions[:-1], masks[:-1]
        elif verdict in ("dragged", "tapped"):
            end = "left"
        elif cut:
            end = "cut"
            actions.pop()
            if not actions:
                skipped.append(f"{game.name} {name}: 물기에서 자르면 남는 걸음이 없다")
                continue
        elif (layer, index) in fell:
            end = "fell"
        else:
            end = "out" if name in result.get("extracted", []) else "let-go"
        above = part[-1].get("above_mm")
        learned = any(row.get("pick", -1) is not None and row.get("pick", -1) >= 0 for row in part)
        tries.append(
            {
                "game": game.name,
                "layer": layer,
                "index": index,
                "who": "real-tap" if tap else "real-q" if learned else "real-rule",
                "tap": tap,
                "verdict": verdict,
                "result": end,
                "over_mm": 0.0 if above is None else round(max(float(above), 0.0), 2),
                "placed": name in result.get("placed", []),
                "reads": reads,
                "actions": actions,
                "masks": masks,
            }
        )
    return tries, skipped


def tries(o: argparse.Namespace) -> None:
    """판 폴더들의 밀기를 한 파일로: `extract_fit.py fit --real <파일>`이 읽는다."""
    fell: dict[str, set[tuple[int, int]]] = {}
    for mark in o.fell:
        game, layer, index = mark.rsplit("/", 2)
        fell.setdefault(game, set()).add((int(layer), int(index)))
    found: list[dict[str, Any]] = []
    left_out: list[str] = []
    for folder in o.games:
        mine = {k for g, marks in fell.items() if g in Path(folder).name for k in marks}
        got, skipped = tries_of(Path(folder), mine, any(c in Path(folder).name for c in o.cut))
        found += got
        left_out += skipped
    ends: dict[str, int] = {}
    for t in found:
        ends[t["result"]] = ends.get(t["result"], 0) + 1
    Path(o.out).write_text(
        json.dumps({"tries": found, "skipped": left_out}, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"실물 판 {len(o.games)}개의 밀기 {len(found)}개 ({', '.join(f'{k} {v}' for k, v in sorted(ends.items()))}),"
        f" 배운 값 망이 고른 것 {sum(t['who'] == 'real-q' for t in found)}개, 뺀 것 {len(left_out)}개 → {o.out}"
    )


def row_of(sent: float, st: Any) -> list[float]:
    """판 프로그램의 걸음 하나(`tower_feel.PushStep`)를 값 망이 보는 읽기 한 줄로 (`senses.READ`)."""
    r = sn.READ.index
    row = [float("nan")] * len(sn.READ)
    row[r("phase")] = float(sn.PUSHING)
    row[r("sent")] = sent
    for name, value in (
        ("at", st.at_mm),
        ("flex", st.flex_mm),
        ("block", st.block_mm),
        ("above", st.above_mm),
        ("beside", st.beside_mm),
        ("below", st.below_mm),
    ):
        row[r(name)] = float("nan") if value is None else float(value)
    return row


def tap_judge(tf: Any, policy: sn.QPolicy, limits: Any, layer: int, index: int) -> Any:
    """톡 쳐 보기의 판단: 닿은 뒤 두 걸음만 1 mm씩 밀고 "tapped"로 그친다 (`senses.tapped`). 그친 자리의 읽기에서 값 망이 "더 밀어
    갈 때"(두 밀기 손짓 가운데 큰 값)와 "그만둘 때"에 매긴 값을 `value`와 `stop_value`에 둔다. 위험과 눈의 판정(`SAFETY`)은
    규칙 그대로 먼저이고, 그때는 값이 없다."""

    class TapJudge(tf.Judge):
        def __init__(self) -> None:
            super().__init__(limits)
            self.reads: list[list[float]] = []
            self.sent = float("nan")
            self.picks: list[int] = []
            self.value: float | None = None
            self.stop_value: float | None = None

        def next_mm(self, at_mm: float) -> float:
            # 첫 걸음(끝면 앞 3 mm까지 다가가기)은 판 프로그램 그대로, 그 뒤는 1 mm씩
            step = super().next_mm(at_mm) if not self.steps else tf.STEP_MM
            self.sent = at_mm + step
            return float(step)

        def add(self, st: Any) -> str:
            rule = super().add(st)
            self.reads.append(row_of(self.sent, st))
            if rule in SAFETY:
                self.picks.append(-1)
                self.sure = True  # 톡은 여기서 접는다: 곁에 더 밀지 묻지 않는다
                return str(rule)
            if not sn.tapped(self.reads):
                self.picks.append(PUSH1)
                return "go"
            q = policy.values(sn.features(np.array(self.reads), layer, index)).mean(axis=0)
            self.value, self.stop_value = float(max(q[PUSH1], q[PUSH4])), float(q[LEAVE])
            self.picks.append(LEAVE)
            self.sure = True
            return "tapped"

    return TapJudge()


def learned_judge(tf: Any, policy: sn.QPolicy, limits: Any, layer: int, index: int) -> Any:
    """`tower_feel`(갈래 007의 모듈)의 `Judge`를 이어, 판정을 배운 값 망에서 내는 것을 만든다."""

    class LearnedJudge(tf.Judge):
        def __init__(self) -> None:
            super().__init__(limits)
            self.reads: list[list[float]] = []
            self.width = tf.STEP_MM
            self.sent = float("nan")
            self.picks: list[int] = []
            self.rng = np.random.default_rng(0)

        def next_mm(self, at_mm: float) -> float:
            # 첫 걸음(끝면 앞 3 mm까지 다가가기)은 판 프로그램 그대로, 그 뒤는 고른 손짓의 폭
            step = super().next_mm(at_mm) if not self.steps else self.width
            self.sent = at_mm + step
            return float(step)

        def add(self, st: Any) -> str:
            rule = super().add(st)
            self.reads.append(row_of(self.sent, st))
            if rule in SAFETY:
                self.picks.append(-1)
                return str(rule)
            mask = np.zeros(ACTIONS, dtype=np.bool_)
            mask[PUSH1] = self.sent + 1.0 <= SENT_MOST_MM
            mask[PUSH4] = self.sent + 4.0 <= SENT_MOST_MM
            mask[GRIP] = st.block_mm is not None and st.block_mm >= GRIP_FROM_MM
            mask[LEAVE] = True
            pick = policy.pick(sn.features(np.array(self.reads), layer, index), mask, self.rng)
            self.picks.append(pick)
            if pick in (PUSH1, PUSH4):
                self.width = tf.STEP_MM if pick == PUSH1 else tf.SLIDE_STEP_MM
                return "go"
            self.sure = True
            return "out" if pick == GRIP else "dragged"

    return LearnedJudge()


def replay(o: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(o.program)))
    import tower_feel as tf  # pyright: ignore[reportMissingImports]

    policy = sn.QPolicy(o.policy)
    names = {PUSH1: "밀기1", PUSH4: "밀기4", GRIP: "물기", LEAVE: "그만", -1: "(규칙)"}
    found = []
    for game in o.games:
        rows = [
            json.loads(s)
            for s in (Path(game) / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
        for a, b in itertools.pairwise(first):
            part = rows[a:b]
            layer, index = part[0]["layer"], part[0]["index"]
            goal = 38.0  # 판 프로그램이 밀기마다 정하는 값이라 기록에 없다: 끝까지 밀림 판정만 이 값을 쓴다 (확인 필요)
            judge = learned_judge(tf, policy, tf.PushLimits(goal_mm=goal), layer, index)
            at, end, widths = -8.0, None, 0
            for row in part:
                step = judge.next_mm(at)
                widths += abs(step - (row["sent_mm"] - at)) < 1e-6
                at = row["sent_mm"]  # 기록의 걸음을 그대로 따라간다
                judge.sent = at
                st = tf.PushStep(
                    **{
                        k: row[k] for k in ("at_mm", "flex_mm", "block_mm", "above_mm", "beside_mm")
                    },
                    base_mm=row["base_mm"],
                    below_mm=row["below_mm"],
                )
                verdict = judge.add(st)
                if verdict != "go":
                    end = (row["k"], row["sent_mm"], verdict, names[judge.picks[-1]])
                    break
            real = part[-1]
            said = (
                f"기록 끝까지 밀기 ({len(part)}걸음)"
                if end is None
                else f"{end[0]}걸음째 {end[1]:.1f} mm에서 {end[3]} → 판정 {end[2]}"
            )
            print(
                f"{Path(game).name[:16]} {layer}층 {index:+d}: 실물은 {real['k']}걸음째 {real['sent_mm']:.1f} mm에서 "
                f"{real['verdict']} | 배운 정책: {said}\n    걸음마다: {' '.join(names[p] for p in judge.picks)}"
            )
            found.append(
                {
                    "game": Path(game).name,
                    "layer": layer,
                    "index": index,
                    "real": {
                        "k": real["k"],
                        "sent_mm": real["sent_mm"],
                        "verdict": real["verdict"],
                    },
                    "learned": None
                    if end is None
                    else {"k": end[0], "sent_mm": end[1], "verdict": end[2], "pick": end[3]},
                    "picks": [names[p] for p in judge.picks],
                    "same_width_steps": int(widths),
                    "steps": len(part),
                }
            )
    out = Path(o.policy).with_name("real_judge.json")
    out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"밀기 {len(found)}개 → {out}")


def taps(o: argparse.Namespace) -> None:
    """실물 밀기의 기록에 톡 판단을 대 본다: 그 밀기의 앞 걸음들만 보고 톡이 어디서 그쳤을지, 그 자리에서 값 망이 매긴 값이 그 블록의
    실제 끝과 맞는지 (값이 높은 블록이 실제로 잘 나왔나). 기록의 걸음을 그대로 따라가므로, 걸음 폭이 톡(1 mm)과 달랐던 걸음 수를 같이 낸다."""
    sys.path.insert(0, str(Path(o.program)))
    import tower_feel as tf  # pyright: ignore[reportMissingImports]

    policy = sn.QPolicy(o.policy)
    found = []
    for game in o.games:
        rows = [
            json.loads(s)
            for s in (Path(game) / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
        for a, b in itertools.pairwise(first):
            part = rows[a:b]
            layer, index = part[0]["layer"], part[0]["index"]
            judge = tap_judge(tf, policy, tf.PushLimits(goal_mm=38.0), layer, index)
            at, end, other = -8.0, None, 0
            for row in part:
                step = judge.next_mm(at)
                other += abs(step - (row["sent_mm"] - at)) > 1e-6
                at = row["sent_mm"]
                judge.sent = at
                st = tf.PushStep(
                    **{
                        k: row[k] for k in ("at_mm", "flex_mm", "block_mm", "above_mm", "beside_mm")
                    },
                    base_mm=row["base_mm"],
                    below_mm=row["below_mm"],
                )
                verdict = judge.add(st)
                if verdict != "go":
                    end = (row["k"], verdict)
                    break
            real = part[-1]
            value = None if judge.value is None else round(judge.value, 3)
            stop = None if judge.stop_value is None else round(judge.stop_value, 3)
            print(
                f"{Path(game).name[:16]} {layer}층 {index:+d}: 실물 밀기는 {real['k']}걸음째 {real['verdict']} | 톡이었다면 "
                + (
                    "기록 끝까지 그치지 않음"
                    if end is None
                    else f"{end[0]}걸음째 {end[1]}, 더 밀어 갈 값 {value}, 그만둘 값 {stop}"
                )
                + f" (폭이 달랐던 걸음 {other})"
            )
            found.append(
                {
                    "game": Path(game).name,
                    "layer": layer,
                    "index": index,
                    "real": real["verdict"],
                    "real_steps": real["k"],
                    "tap": None if end is None else {"k": end[0], "verdict": end[1]},
                    "value": value,
                    "stop_value": stop,
                    "other_width_steps": int(other),
                }
            )
    out = Path(o.policy).with_name("real_taps.json")
    out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"밀기 {len(found)}개 → {out}")


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("program", help="갈래 007의 폴더 (tower_feel.py가 있는 곳)")
    r.add_argument("policy")
    r.add_argument("games", nargs="+")
    r = sub.add_parser("taps")
    r.add_argument("program", help="갈래 007의 폴더 (tower_feel.py가 있는 곳)")
    r.add_argument("policy")
    r.add_argument("games", nargs="+")
    t = sub.add_parser("tries")
    t.add_argument("games", nargs="+")
    t.add_argument("--out", required=True)
    t.add_argument(
        "--fell",
        action="append",
        default=[],
        help="당기다가 탑이 무너진 밀기: <판 이름에 든 글>/<층>/<자리> (판 기록에 없어 사람이 적는다)",
    )
    t.add_argument(
        "--cut",
        action="append",
        default=[],
        help="물기에서 자를 판 (이름에 든 글): 그 판의 당기기 프로그램이 지금 것과 다를 때",
    )
    o = a.parse_args()
    {"replay": replay, "taps": taps, "tries": tries}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
