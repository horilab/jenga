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

실물 당기기의 걸음(12-25부터 판 프로그램이 숫자로 남긴다)에 값 망의 당기기 판단을 대 보기 (당기기를 값 망에 맡기기 전의 기록 시험.
판 뒤 명령 `cycle.py after`가 같이 돌린다):

    python real_judge.py pulls <q.npz> <real_tries.json> [--steps]
"""

import argparse
import itertools
import json
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import real_notes as rn
import senses as sn

PUSH1, PUSH4, GRIP, LEAVE = 0, 1, 2, 3
"""`extract.py`의 손짓 번호 (밀기 단계에서 고를 수 있는 넷)"""
PULL, PULL_DOWN, PULL_UP, PULL_FAR, RELEASE = 4, 5, 6, 7, 8
"""`extract.py`의 손짓 번호 (당기기 단계의 다섯)"""
NUDGE_MM, NUDGE_MOST_MM = 0.5, 2.0
"""`extract.py`의 같은 이름: 당기며 낮추거나 높이는 한 번의 양과 그 끝"""
FAR_SPLIT_MM = 5.5
"""실물 당기기 걸음을 손짓으로 옮기는 경계: 이보다 길면 멀리 당기기다 (트윈은 3 mm와 8 mm. 실물 프로그램은 3 ~ 5 mm씩 보며 가다가
반쯤 나오면 8 ~ 16 mm씩 간다)"""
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


def pull_mask(nudge: float) -> int:
    """당기기 단계에서 고를 수 있는 손짓을 `extract.py`의 꼴(비트)로."""
    m = 1 << PULL | 1 << PULL_FAR | 1 << RELEASE
    if nudge - NUDGE_MM >= -NUDGE_MOST_MM:
        m |= 1 << PULL_DOWN
    if nudge + NUDGE_MM <= NUDGE_MOST_MM:
        m |= 1 << PULL_UP
    return m


def pull_part(
    grasp: dict[str, Any], pushed: list[list[float]]
) -> tuple[list[list[float]], list[int], float]:
    """블록을 한 번 물어 당긴 것(`real_notes.read_pulls`의 묶음 하나)을 당기기 단계의 읽기들과 손짓들로 (읽기들, 손짓들, 당기며
    위층이 끌려온 합 [mm]). pushed는 그 블록을 민 걸음들의 읽기다.

    - 읽기 한 줄은 손짓을 고르는 자리다: 문 뒤, 그리고 당긴 걸음마다 그 뒤. 보낸 양은 문 자리에서 당긴 양, 끝이 들린 양은 블록이
      뜬 양, 손가락 폭은 문 폭, 낮춘 양은 손을 낮춘 합(음수)이다.
    - 위층과 아래층이 간 양은 밀기 끝의 값(끝 세 걸음의 가운데: 값 망의 칸이 보는 것과 같다)에서 걸음마다 따라온 양을 더해 간다.
      안 읽힌 걸음에서는 그대로 둔다. 블록이 간 양과 옆 블록은 당기는 동안 재지 않는다: 블록은 빈 칸(칸은 당긴 양으로 대신한다),
      옆 블록은 밀기 끝의 값 그대로다 (확인 필요).
    - 손짓: 걸음이 `FAR_SPLIT_MM`보다 길면 멀리 당기기, 그 걸음 앞에 손을 낮췄으면 낮추며 당기기다. 도로 넣고 낮춰 다시 당긴 것도
      낮추며 당기기 하나로 옮긴다: 트윈에는 도로 넣는 손짓이 없다 (확인 필요). 손짓의 수는 당긴 걸음의 수다. 다만 지킴이에 서거나
      블록을 놓친 걸음은 끝까지 가지 못해 걸음 줄이 없다: 끝 줄에 적힌 가려던 데(`to`)로 그 걸음의 손짓을 끝에 하나 더한다
      (그 걸음이 시도를 끝낸 손짓이다). 놓기는 `tries_of`가 끝에 맞춰 붙인다.
    - 끌려온 합은 걸음마다 위층이 아래층보다 더 따라온 길이를 더한 것이다 (판 프로그램의 `Step.lead`와 같다: 팔이 셈보다 덜 간
      만큼은 위아래 층이 똑같이 따라온 것처럼 읽힌다). 끝 점수의 "위층이 끌려간 양"에 쓴다.
    """
    r = sn.READ.index
    push = np.array(pushed, dtype=np.float64)
    level = {col: sn._mid(push[-3:, r(col)]) for col in ("above", "below", "beside")}
    width = grasp.get("width_mm")
    drag = 0.0

    def state(m: dict[str, Any]) -> list[float]:
        row = [float("nan")] * len(sn.READ)
        row[r("phase")] = float(sn.PULLING)
        row[r("sent")] = row[r("at")] = float(m["at"])
        row[r("flex")] = 0.0
        row[r("above")], row[r("below")] = level["above"], level["below"]
        row[r("beside")] = level["beside"]
        row[r("end_up")] = float(m["rise"])
        row[r("width")] = 16.6 if width is None else float(width)
        row[r("nudge")] = 0.0 - float(m["low"])
        return row

    def gesture(run: float, lowered: bool) -> int:
        return PULL_DOWN if lowered else PULL_FAR if run >= FAR_SPLIT_MM else PULL

    first = {"at": 0.0, "rise": grasp.get("rise0") or 0.0, "low": 0.0}
    reads, actions = [state(first)], list[int]()
    lowered = False
    for m in grasp["moves"]:
        level["above"] += m["upper"] or 0.0
        level["below"] += m["lower"] or 0.0
        drag += 0.0 if m["upper"] is None else m["upper"] - (m["lower"] or 0.0)
        if m["what"] == "lower":
            lowered = lowered or m["by"] > 0.0
        if m["what"] != "step":
            continue
        run = m["run"] if m["run"] is not None else m["at"] - reads[-1][r("sent")]
        actions.append(gesture(run, lowered))
        reads.append(state(m))
        lowered = False
    if grasp.get("how") in ("stuck", "missed"):  # 지킴이에 섰거나 놓친 걸음
        to = grasp.get("to")
        actions.append(gesture(0.0 if to is None else float(to) - reads[-1][r("sent")], lowered))
    return reads, actions, drag


def push_read(row: Mapping[str, Any], ends: bool = False) -> list[float]:
    """걸음 기록 한 줄(`tool/steps.jsonl`)을 값 망이 보는 읽기 한 줄로 (`senses.READ`). 잰 그대로다: `learned_judge`가 판 중에 넣는
    것과 같다. ends면 위층 칸은 그 걸음의 블록마다 읽은 값(faces)에서 끝면이 보이는 층만으로 낸 믿을 읽기다 (`senses.seen_above`.
    그 눈으로 배운 값 망이 보는 것이고, 읽을 것이 없으면 빈 칸이다). 블록마다의 읽기 대신 거기서 이미 낸 값(`seen_above_mm`:
    데이터셋으로 옮긴 실물 밀기, `vla_data.rows_of`)이 적힌 줄은 그 값을 쓴다."""
    r = sn.READ.index
    read = [float("nan")] * len(sn.READ)
    read[r("phase")] = float(sn.PUSHING)
    read[r("sent")] = float(row["sent_mm"])
    for col in ("at", "flex", "block", "above", "beside", "below"):
        v = row.get(f"{col}_mm")
        read[r(col)] = float("nan") if v is None else float(v)
    if ends and "seen_above_mm" in row:
        seen = row["seen_above_mm"]
        read[r("above")] = float("nan") if seen is None else float(seen)
    elif ends:
        read[r("above")] = sn.seen_above(row.get("faces"), int(row["layer"]))
    return read


def told(policy: sn.QPolicy, part: Sequence[Mapping[str, Any]]) -> list[int]:
    """실물 밀기 하나의 걸음 줄들에서, 걸음마다 그 값 망이 그 자리에서 골랐을 손짓 (`learned_judge`가 판 중에 하는 것과 같은 읽기와
    같은 막기). 걸음은 이미 간 것이고 답만 붙인다: 실물 걸음의 그림에 교사의 답을 달아 SmolVLA를 가르치는 데 쓴다
    (`vla_data.py --relabel`)."""
    layer, index = int(part[0]["layer"]), int(part[0]["index"])
    rng = np.random.default_rng(0)
    reads: list[list[float]] = []
    picks: list[int] = []
    for row in part:
        reads.append(push_read({**row, "layer": layer}, ends_of(policy)))
        bits = mask_of(float(row["sent_mm"]), row.get("block_mm"))
        mask = np.array([bool(bits >> k & 1) for k in range(ACTIONS)])
        picks.append(policy.pick(sn.features(np.array(reads), layer, index), mask, rng))
    return picks


def fell_at(part: Sequence[Mapping[str, Any]], layer: int) -> int | None:
    """밀다가 탑이 무너진 밀기의 걸음 줄들에서, 무너진 뒤의 첫 줄 번호: 둘 넘게 읽히던 위층의 면이 그때부터 끝까지 하나 넘게 읽히지 않는다.
    12-27 실물 11층이 그랬다 (3개씩 읽히다 31걸음째부터 0, 0, 0, 1, 1). 무너지지 않은 밀기 20번에는 그런 줄이 없었다. 블록마다의
    읽기가 없는 앞 판이거나 위층이 끝까지 읽혔으면 None이다."""
    up = [
        sum(
            v is not None and int(k.split("/")[0]) > layer
            for k, v in (row.get("faces") or {}).items()
        )
        for row in part
    ]
    last = next((i for i in range(len(up) - 1, -1, -1) if up[i] >= 2), None)
    return None if last is None or last + 1 >= len(up) else last + 1


FLEX_PUSH = re.compile(r"^\d+-(?P<layer>\d+)(?P<index>[+-]\d+)")
"""다시 읽은 휨에 적힌 밀기 이름: <번호>-<층><자리> (판 프로그램이 걸음 장에 붙이는 꼬리표 `tool/<밀기>/<걸음>`에서 온다)"""


def put_flex(rows: Sequence[Mapping[str, Any]], again: Mapping[str, Any]) -> list[dict[str, Any]]:
    """걸음 줄들의 휨을 판 뒤에 기록 장에서 다시 읽은 것(갈래 007 `flex_again.py`가 쓴 꼴)으로 바꾼 새 줄들.

    밀기는 차례와 층, 자리, 걸음 번호로 맞춘다. 다시 읽은 것에 없는 밀기는 판 중에 읽은 대로 두고, 있는데 안 읽힌 걸음은 모르는
    것(None)으로 둔다: 한 밀기 안에서 두 읽개의 값을 섞지 않는다. 판에 없는 밀기나 어긋난 차례가 적혀 있으면 멈춘다."""
    out = [dict(row) for row in rows]
    first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
    spans = iter(itertools.pairwise(first))
    for push in again["pushes"]:
        name = FLEX_PUSH.match(push["push"])
        if name is None:
            raise ValueError(f"다시 읽은 휨의 밀기 이름을 모른다: {push['push']}")
        key = (int(name["layer"]), int(name["index"]))
        flex = {int(step["k"]): step["flex_mm"] for step in push["steps"]}
        for a, b in spans:
            if (rows[a]["layer"], rows[a]["index"]) == key and set(flex) <= {
                row["k"] for row in rows[a:b]
            }:
                for row in out[a:b]:
                    row["flex_mm"] = flex.get(row["k"])
                break
        else:
            raise ValueError(
                f"다시 읽은 휨이 판의 걸음 기록과 안 맞는다: {push['push']} (걸음 {len(flex)}개)에 맞는 밀기가 그 차례에 없다"
            )
    return out


def tries_of(
    game: Path,
    fell: Collection[tuple[int, int]] = (),
    cut: bool = False,
    flex: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """실물 판 하나의 밀기들을 값 망이 배우는 꼴의 시도로 바꾼다 (바꾼 시도들, 뺀 밀기와 그 까닭).

    - 걸음마다의 읽기는 `learned_judge`가 판 중에 값 망에 넣는 것과 같다 (잰 그대로). 줄이 둘이다: `reads`는 판의 눈이 낸
      위층 값(위층 모두에서 가장 큰 것) 그대로이고, `reads_ends`는 위층을 끝면이 보이는 층만으로 읽은 것이다 (`push_read`의 ends.
      당기기 줄은 저마다 제 밀기 끝의 값에서 이어 간다). 값 망은 배운 눈의 줄을 쓴다 (`extract_fit.py fit --ends`).
    - 손짓: 다음 걸음의 폭이 1 mm 밀기나 4 mm 밀기이고, 마지막은 실물의 판정이다 (끝까지 밀림 → 물기, 끌림 → 그만두기).
    - flex를 주면 휨은 판 뒤에 기록 장에서 다시 읽은 것을 쓴다 (`put_flex`): 판 중에 휨을 못 읽은 밀기도 무엇을 읽을 수 있었는지로
      배운다 (12-27 판의 둘째 도구 차례는 한 걸음도 못 읽었다).
    - 끝: 그만두기는 "left". 물기는 그 블록이 빼낸 목록에 있으면 "out", fell(층, 자리)에 적어 주면 "fell", 둘 다 아니면 "let-go"다.
      끝까지 밀어 놓고 물러 가 보지 못한 블록(빼러 가기 전에 판이 끝났다)은 끝을 모른다 ("cut". 당기기를 숫자로 남기는 판에서만 안다).
      당기다가 탑이 무너진 것은 판 기록에 없어 사람이 적어 준다 (기록의 fell은 탑 위에 놓았다가 떨어진 블록이다).
      물기 뒤(당기기)는 실물에서 판 프로그램이 했다: 물기에서 시도가 끝난 것으로 치고 그 끝만 가져온다.
    - cut이면 물기에서 자른다 ("cut"): 물기 뒤의 끝은 그때의 당기기 프로그램이 낸 것이라, 그 프로그램이 바뀐 뒤에는 밀기 걸음만 쓴다
      (손짓이 읽기보다 하나 적다: 마지막 읽기는 다음 걸음의 값을 이어 받는 자리다).
    - 규칙이 위험이나 눈 때문에 끝낸 밀기(탑이 통째로 밀림, 안 닿음, 안 보임)는 고른 것이 아니라서 뺀다.
    - 톡 쳐 본 것("tapped"로 끝난 밀기)은 짧은 시도로 옮긴다: 밀기 걸음들 뒤에 그만두기, 끝은 "left", 누가는 "real-tap"이다.
      그만둔 것은 정책이 고른 것이 아니라 톡의 차례라서 따로 적는다 (`tap`).
    - 밀다가 탑이 무너진 밀기(fell에 있는데 물기나 그만두기로 끝나지 않았다)는 무너뜨린 걸음이 끝이다 ("fell"): 무너진 뒤에 읽은 줄들
      (`fell_at`. 블록마다의 읽기로 가를 수 없으면 마지막 줄)은 버리고, 그 앞 걸음의 밀기가 무너뜨린 손짓이다.
    - 당기기: 판 프로그램이 당기는 걸음을 숫자로 남긴 판(12-25부터, `tool/pulls.jsonl`)은 물기 뒤에 당기기 단계가 붙는다
      (`pull_part`. 옆에서 보는 걸음은 실물 프로그램에 없어 물기에서 바로 당기기로 간다). 그 블록을 마지막으로 문 것만 쓴다.
      끝을 맺는 손짓은 실물의 끝에 맞춘다: 다 빼낸 것과 당기다 탑이 무너진 것은 마지막 당긴 걸음이 끝이고, 풀어 놓은 것은 놓기,
      지킴이에 서서 놓은 것은 그 걸음(당기기)이 끝이다. 당기다 판이 끊겼는데 탑은 서 있었으면 끝을 모른다 ("cut").
    """
    rows = [
        json.loads(s)
        for s in (game / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    rows = rows if flex is None else put_flex(rows, flex)
    result = json.loads((game / "tool/summary.json").read_text(encoding="utf-8")).get("result", {})
    r = sn.READ.index
    first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
    written = rn.read_pulls(game)
    grasps = [] if cut or written is None else written
    tries: list[dict[str, Any]] = []
    skipped: list[str] = []
    for a, b in itertools.pairwise(first):
        part = rows[a:b]
        layer, index = int(part[0]["layer"]), int(part[0]["index"])
        # 이 밀기 뒤에, 같은 블록을 다시 밀기 전에 문 것들
        later = [x for x in rows[b:] if x["k"] == 1 and (x["layer"], x["index"]) == (layer, index)]
        since, until = part[-1].get("t"), later[0].get("t") if later else None
        mine = [
            g
            for g in grasps
            if (g["layer"], g["index"]) == (layer, index)
            and (since is None or g["t"] >= since)
            and (until is None or g["t"] < until)
        ]
        name = f"{layer}층 {index:+d}"
        verdict = part[-1]["verdict"]
        tap = verdict == "tapped"
        toppled = (
            verdict not in ("out", "dragged", "tapped") and (layer, index) in fell and len(part) > 1
        )
        if verdict not in ("out", "dragged", "tapped") and not toppled:
            skipped.append(f"{game.name} {name}: {verdict}")
            continue
        if toppled:
            part = part[: (fell_at(part, layer) or len(part) - 1) + 1]
        reads, seen, actions, masks = [], [], [], []
        for i, row in enumerate(part):
            reads.append(push_read(row))
            seen.append(push_read({**row, "layer": layer}, ends=True))
            if i + 1 < len(part):
                wide = part[i + 1]["sent_mm"] - row["sent_mm"] >= STEP_SPLIT_MM
                act = PUSH4 if wide else PUSH1
            else:
                act = GRIP if verdict == "out" else LEAVE
            actions.append(act)
            masks.append(mask_of(float(row["sent_mm"]), row.get("block_mm")) | 1 << act)
        if toppled:
            end = "fell"
            reads, seen, actions, masks = reads[:-1], seen[:-1], actions[:-1], masks[:-1]
        elif verdict in ("dragged", "tapped"):
            end = "left"
        elif cut or (
            written is not None
            and not mine
            and (layer, index) not in fell
            and name not in result.get("extracted", [])
        ):
            end = "cut"
            actions.pop()
            if not actions:
                skipped.append(f"{game.name} {name}: 물기에서 자르면 남는 걸음이 없다")
                continue
        elif (layer, index) in fell:
            end = "fell"
        else:
            end = "out" if name in result.get("extracted", []) else "let-go"
        above = part[-2 if toppled else -1].get("above_mm")
        over = 0.0 if above is None else max(float(above), 0.0)
        pull: dict[str, Any] | None = None
        held = [g for g in mine if g["gripped"]]
        if verdict == "out" and end != "cut" and held:
            last = held[-1]
            more, acts, drag = pull_part(last, reads)
            how = last["end"]
            if how == "left" or last["blocked"]:
                acts.append(RELEASE)  # 그 자리에 풀어 놓았다
            elif how == "missed":
                pass  # 당기다 지킴이에 섰거나 놓쳤다: 그 걸음이 끝이다 (`pull_part`가 붙였다)
            elif how == "" and end != "fell":
                end = "cut"  # 당기다 판이 끊겼고 탑은 서 있었다: 끝을 모른다
            elif acts:
                more = more[:-1]  # 마지막 당긴 걸음이 끝이다 (다 빼냈다, 탑이 무너졌다)
            else:
                acts.append(PULL)  # 걸음이 하나도 안 남았다: 문 자리에서 당긴 것이 끝이다
            taken = [*acts, *([] if end != "cut" else [PULL])][: len(more)]
            seen += pull_part(last, seen)[0][: len(more)]
            reads += more
            actions += acts
            masks += [
                pull_mask(row[r("nudge")]) | 1 << a for row, a in zip(more, taken, strict=True)
            ]
            over += max(drag, 0.0)
            pull = {
                "steps": len(last["steps"]),
                "low_mm": max((m["low"] for m in last["moves"]), default=0.0),
                "back": sum(m["what"] == "back" for m in last["moves"]),
                "grasps": len(mine),
                "end": how or ("fell" if end == "fell" else ""),
            }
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
                "over_mm": round(over, 2),
                "placed": name in result.get("placed", []),
                "reads": reads,
                "reads_ends": seen,
                "actions": actions,
                "masks": masks,
                **({} if pull is None else {"pull": pull}),
            }
        )
    return tries, skipped


def flex_again(folder: str | Path, game: str) -> dict[str, Any] | None:
    """그 판의 휨을 다시 읽어 둔 것 (`<folder>/<판 이름>.json`). 없으면 None이다."""
    file = Path(folder) / f"{game}.json"
    if not str(folder) or not file.exists():
        return None
    return json.loads(file.read_text(encoding="utf-8"))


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
        cut = any(c in Path(folder).name for c in o.cut)
        got, skipped = tries_of(Path(folder), mine, cut, flex_again(o.flex, Path(folder).name))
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


def row_of(sent: float, st: Any, ends: bool = False, layer: int = 0) -> list[float]:
    """판 프로그램의 걸음 하나(`tower_feel.PushStep`)를 값 망이 보는 읽기 한 줄로 (`senses.READ`). ends면 위층 칸은 그 걸음의
    블록마다 읽은 값(`PushStep.faces`)에서 끝면이 보이는 층(layer층 위)만으로 낸 믿을 읽기다 (`push_read`와 같다)."""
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
    if ends:
        row[r("above")] = sn.seen_above(getattr(st, "faces", None), layer)
    return row


def ends_of(policy: Any) -> bool:
    """그 값 망이 위층을 끝면이 보이는 층만으로 읽게 배웠는가 (`senses.QPolicy.ends`. 그 표시가 없는 것은 판의 눈이다)."""
    return bool(getattr(policy, "ends", False))


def faces_of(tf: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    """걸음 기록 한 줄에서 `tower_feel.PushStep`에 줄 블록마다의 읽기 (그 칸이 없는 앞 판 프로그램이면 빈 것)."""
    return {"faces": row.get("faces")} if "faces" in tf.PushStep.__dataclass_fields__ else {}


def eyes_fit(tf: Any, policy: sn.QPolicy) -> None:
    """끝면 층만 읽는 눈으로 배운 값 망은, 판 프로그램이 걸음마다 블록별 읽기를 실어 줘야 쓸 수 있다 (`PushStep.faces`). 없는 판
    프로그램에 물리면 위층 칸이 늘 비어 조용히 틀린 판단을 하므로, 판정을 만들 때 멈춘다."""
    if ends_of(policy) and "faces" not in getattr(tf.PushStep, "__dataclass_fields__", {}):
        raise ValueError(
            "이 값 망은 위층을 끝면이 보이는 층만으로 읽게 배웠다: 판 프로그램의 걸음(PushStep)에 블록마다 읽은 값(faces)이 없다"
        )


def tap_judge(tf: Any, policy: sn.QPolicy, limits: Any, layer: int, index: int) -> Any:
    """톡 쳐 보기의 판단: 닿은 뒤 두 걸음만 1 mm씩 밀고 "tapped"로 그친다 (`senses.tapped`). 그친 자리의 읽기에서 값 망이 "더 밀어
    갈 때"(두 밀기 손짓 가운데 큰 값)와 "그만둘 때"에 매긴 값을 `value`와 `stop_value`에 둔다. 위험과 눈의 판정(`SAFETY`)은
    규칙 그대로 먼저이고, 그때는 값이 없다."""
    eyes_fit(tf, policy)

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
            self.reads.append(row_of(self.sent, st, ends_of(policy), layer))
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
    eyes_fit(tf, policy)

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
            self.reads.append(row_of(self.sent, st, ends_of(policy), layer))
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
                    **faces_of(tf, row),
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
                    **faces_of(tf, row),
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


GESTURES = {
    PULL: "당기기",
    PULL_DOWN: "낮추며 당기기",
    PULL_UP: "올리며 당기기",
    PULL_FAR: "멀리 당기기",
    RELEASE: "놓기",
}


def pull_views(policy: Any, t: dict[str, Any]) -> list[dict[str, Any]]:
    """당기기 단계가 붙은 시도 하나에서, 손짓을 고르는 자리마다 값 망이 그 자리까지의 읽기에 매긴 값.

    자리마다 당긴 양(`at_mm`), 실물이 한 손짓(`did`. 끝을 모르는 당기기의 마지막 자리는 None), 값 망이 골랐을 손짓(`best`), 고를 수
    있는 손짓마다의 값(`values`)이다. 고를 수 있는 손짓은 트윈의 것이다 (`pull_mask`): 실물이 한 손짓을 더하지 않는다."""
    r = sn.READ.index
    # 끝면 층만 읽는 눈으로 배운 값 망에는 그 눈으로 읽은 줄을 넣는다 (`tries_of`)
    reads = np.array(t["reads_ends" if ends_of(policy) else "reads"], dtype=np.float64)
    seen: list[dict[str, Any]] = []
    for i in np.flatnonzero(reads[:, r("phase")] == sn.PULLING):
        q = policy.values(sn.features(reads[: i + 1], t["layer"], t["index"])).mean(axis=0)
        mask = pull_mask(float(reads[i, r("nudge")]))
        values = {a: round(float(q[a]), 3) for a in range(ACTIONS) if mask >> a & 1}
        seen.append(
            {
                "at_mm": float(reads[i, r("sent")]),
                "did": t["actions"][i] if i < len(t["actions"]) else None,
                "best": max(values, key=lambda a: values[a]),
                "values": values,
            }
        )
    return seen


def pull_told(t: dict[str, Any], seen: list[dict[str, Any]]) -> dict[str, Any]:
    """한 시도의 당기기를 한 줄로: 실물의 끝, 손짓 수, 값 망과 같은 손짓 수, 값 망이 처음 놓으라고 한 자리와 실물이 그 뒤에 더 한 손짓 수."""
    did = [v for v in seen if v["did"] is not None]
    stop = next((k for k, v in enumerate(seen) if v["best"] == RELEASE), None)
    return {
        "game": t["game"],
        "layer": t["layer"],
        "index": t["index"],
        "result": t["result"],
        "end": t["pull"]["end"],
        "steps": len(did),
        "same": sum(v["did"] == v["best"] for v in did),
        "release_at_mm": None if stop is None else seen[stop]["at_mm"],
        "real_after": None if stop is None else sum(v["did"] != RELEASE for v in did[stop:]),
    }


def pulls(o: argparse.Namespace) -> None:
    """실물 당기기의 기록에 값 망의 당기기 판단을 대 본다 (기록 시험: 실물에서 당기기를 값 망에 맡기기 전에 본다).

    보는 것은 둘이다. 깨끗이 빠진 당기기에서 값 망이 중간에 놓으라고 하지 않았는가, 풀어 놓거나 탑이 무너진 당기기에서 값 망이 그 전에
    놓으라고 했는가. 실물의 당기기는 규칙 프로그램이 한 것이라, 값 망이 달리 골랐을 때 어떻게 됐을지는 이 기록으로 알 수 없다."""
    policy = sn.QPolicy(o.policy)
    book = json.loads(Path(o.tries).read_text(encoding="utf-8"))["tries"]
    found = []
    for t in book:
        if "pull" not in t:
            continue
        seen = pull_views(policy, t)
        told = pull_told(t, seen)
        found.append({**told, "views": seen})
        stop = told["release_at_mm"]
        print(
            f"{t['game'][:16]} {t['layer']}층 {t['index']:+d}: 실물 끝 {t['result']}"
            f" ({told['end'] or '끝 줄 없음'}), 손짓 {told['steps']} 가운데 값 망과 같은 것 {told['same']} | 값 망이 놓으라고 한 첫 자리: "
            + (
                "없음"
                if stop is None
                else f"{stop:.0f} mm 당긴 데 (실물은 그 뒤 손짓 {told['real_after']}개를 더 했다)"
            )
        )
        if o.steps:
            for v in seen:
                values = ", ".join(f"{GESTURES[a]} {q:+.3f}" for a, q in v["values"].items())
                did = "" if v["did"] is None else GESTURES.get(v["did"], str(v["did"]))
                print(
                    f"    {v['at_mm']:5.1f} mm: 실물 {did or '(끝을 모름)'} | 값 망 {GESTURES[v['best']]} | {values}"
                )
    clean = [f for f in found if f["result"] == "out"]
    bad = [f for f in found if f["result"] in ("fell", "let-go")]
    print(
        f"당기기 단계가 붙은 시도 {len(found)}개 | 깨끗이 빠진 {len(clean)}개 가운데 값 망이 중간에 놓으라고 한 것"
        f" {sum(f['release_at_mm'] is not None for f in clean)} | 풀어 놓거나 무너진 {len(bad)}개 가운데 값 망이 실물보다 먼저 놓으라고"
        f" 한 것 {sum(bool(f['real_after']) for f in bad)}"
    )
    out = Path(o.policy).with_name("real_pulls.json")
    out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")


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
    t.add_argument(
        "--flex",
        default="",
        help="판 뒤에 기록 장에서 다시 읽은 휨의 폴더 (갈래 007 flex_again.py의 --out). 있는 판은 그 휨을 쓴다",
    )
    p = sub.add_parser("pulls")
    p.add_argument("policy")
    p.add_argument("tries", help="`tries`가 쓴 파일 (판 뒤 명령의 real_tries.json)")
    p.add_argument("--steps", action="store_true", help="자리마다의 값도 찍는다")
    o = a.parse_args()
    {"replay": replay, "taps": taps, "tries": tries, "pulls": pulls}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
