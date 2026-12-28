"""실물 판이 남긴 글 기록에서 당기기 걸음과 놓기를 되읽는다 (갈래 008).

판 프로그램(갈래 007)이 걸음마다 숫자로 적는 것은 밀기뿐이다 (`tool/steps.jsonl`). 당기기와 놓기는 사람이 읽는 글로만 남는다
(`tool/summary.json`의 notes). 판 프로그램을 고치지 않고 그 글에서 숫자를 되읽어, 실물 기록에 당기기와 놓기가 얼마나 있는지 세고
(`wants.py`), 뒤에 학습 기록으로 옮길 재료로 둔다.

- 글의 꼴은 갈래 007의 `tower_grip.pull_out`, `push_tower.take_out`, `tower_place`가 쓰는 그대로다. 그 글이 바뀌면 여기가 못 읽는다:
  당기기나 놓기의 글인데 못 읽은 줄을 `unread`로 같이 내고, 시험이 리허설 기록의 글로 꼴을 지킨다.
- 숫자는 글에 적힌 자리수(0.1 mm)까지다.
- 12-25부터 판 프로그램은 당기는 동안의 숫자를 따로 쓴다 (`tool/pulls.jsonl`: 문 때, 걸음마다, 도로 넣을 때, 손을 낮출 때,
  끝에 한 줄씩). 글에는 없는 것(걸음마다의 손을 낮춘 양, 문 폭)이 거기에 있다: 그 파일이 있으면 당기기는 거기서 읽고
  (`read_pulls`), 놓기와 무너짐은 그대로 글에서 읽는다.
- 탑이 무너진 판: 프로그램이 다시 보고 탑이 없는 것을 알았거나("탑이 무너졌다"는 글), 곁에서 표시했으면(판 폴더의 `fell` 파일:
  갈래 007 `evening.sh mark fell [push|pull|place]`), 그때 손대던 블록(`fell_block`)과 하던 일(`fell_during`)을 낸다. 하던 일은
  표시에 적힌 것이 먼저이고(사람이 본 때가 맞다), 없으면 무너졌다는 글 바로 앞의 일이다. 당기다 끊겼는데 무너졌는지 기록에 없는
  당기기는 `open`으로 낸다: 끝을 짐작하지 않는다.

    python real_notes.py <판 폴더...>      # 판마다 읽은 것을 찍는다
"""

import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

WHERE = r"(?P<layer>\d+)층 (?P<index>[+-]\d+)"
NUM = r"[+-]?\d+(?:\.\d+)?"
READ = rf"(?:안 읽힘|{NUM})"
GRIP = re.compile(
    rf"{WHERE}: 오므리며 블록이 (?P<rise>{NUM}) mm (?:떴다|떴고 (?:나온 끝이 (?P<tilt>{NUM})° 들렸다|기운 것은 안 읽혔다))"
)
"""물 때의 글. 12-28 새벽부터는 뜬 양 뒤에 나온 끝이 들린 각을 같이 말한다 (못 읽었으면 그렇다고 말한다)"""
STEP = re.compile(
    rf"{WHERE}: (?P<at>\d+) mm 당김 \(이번 (?P<run>{NUM})\): 위층 (?P<upper>{READ}), 아래층 (?P<lower>{READ}),"
    rf" 가장 많이 (?P<most>{NUM}) mm, 뜬 양 (?P<rise>{NUM})(?P<said> → 끌려온다| → 한 블록만)?"
)
LOWER = re.compile(
    rf"{WHERE}: 손을 (?P<low>{NUM}) mm 낮춘 데서 다시 당긴다 \((?P<tries>\d+)번째, 뜬 양 (?P<rise>{NUM})\)"
)
OWN_WAY = re.compile(rf"{WHERE}: 블록이 (?P<deg>\d+)° 돌아 있어 그 길이 방향으로 당긴다")
OUT = re.compile(rf"{WHERE}: 뺐다")
LEFT = re.compile(rf"{WHERE}: 위층이 끌려와 그 자리에 두었다")
MISSED = re.compile(rf"{WHERE}: 끝에서 (?P<mm>\d+) mm를 물어 못 뺐다")
PLACED = re.compile(rf"{WHERE}: 탑 위 \((?P<to>-?\d+, -?\d+, -?\d+)\)에 놓았다")
NOT_PLACED = re.compile(rf"{WHERE}: 못 놓았다")
DROPPED = re.compile(rf"{WHERE}: 위에 놓았지만 떨어졌다")
TOUCH = re.compile(
    rf"놓기 (?P<to_layer>\d+)층 (?P<to_index>[+-]\d+) \(탑에서 길이로 (?P<along>{NUM}), 옆으로 (?P<side>{NUM}) mm,"
    rf" 여유 (?P<room>{NUM}) mm\): 닿음 (?P<felt>.*)"
)
SEEN = re.compile(
    r"(?P<what>놓기|물기)-(?P<tag>[\d+-]+): 가까이서 잰 벗어남 (?P<read>\{.*?\}) \([^)]*\)"
    r" → (?:\[(?P<move>[^\]]*)\] mm 옮긴다|(?P<instead>.*))"
)
"""손을 대기 전에 가까이서 잰 것: 물기는 꼬리표가 층과 자리(09+0), 놓기는 차례 번호다. 옮기지 않았으면(못 쟀다, 탑이 믿는 자리에
없다) 옮긴 양이 없고 그 글을 둔다"""
BLOCKED = re.compile(rf"{WHERE} 빼기 막힘: (?P<why>.*)")
FELL = re.compile(r"탑이 무너졌다")
TIME = re.compile(r"^\[\s*(?P<t>\d+(?:\.\d+)?) s\] ")
ABOUT = (
    "당김",
    "낮춘 데서",
    "오므리며",
    "뺐다",
    "못 뺐다",
    "놓았다",
    "못 놓았다",
    "닿음",
    "가까이서 잰 벗어남",
)
"""당기기나 놓기의 글이라고 보는 낱말: 이것이 든 줄을 어느 꼴로도 못 읽으면 unread로 센다"""


def number(text: str) -> float | None:
    return None if text == "안 읽힘" else float(text)


def read_notes(
    notes: list[str],
    marked: bool | str = False,
    pushes: Sequence[tuple[float, int, int]] = (),
) -> dict[str, Any]:
    """글 기록의 줄들 → 당기기들(`pulls`), 놓기들(`places`), 탑이 무너졌는지(`fell`)와 그때 손대던 블록(`fell_block`)과 하던
    일(`fell_during`: "push", "pull", "place", 모르면 ""), 끝이 글에 없는 당기기(`open`), 못 읽은 줄들(`unread`).

    marked는 곁에서 무너졌다고 표시한 것이다 (참이거나, 그때 하던 일의 이름). pushes는 걸음 기록에서 읽은 밀기들이다 (끝난 때,
    층, 자리): 밀다가 무너진 것을 가르는 데 쓴다.

    당기기 하나는 블록을 한 번 물어 당긴 것이다: 걸음마다 (당긴 양, 이번에 간 양, 위층·아래층이 따라온 양, 뜬 양, 프로그램의 판정)과,
    손을 낮춰 다시 당긴 때, 끝("out" 뺐다, "left" 위층이 끌려와 두었다, "missed" 못 뺐다, "" 글에 없다)."""
    pulls: list[dict[str, Any]] = []
    places: list[dict[str, Any]] = []
    unread: list[str] = []
    open_pull: dict[tuple[int, int], dict[str, Any]] = {}
    aims: dict[tuple[int, int], dict[str, Any]] = {}
    seen: dict[str, Any] | None = None
    touch: dict[str, Any] | None = None
    fell_t: float | None = None
    doing: list[tuple[float, str, tuple[int, int]]] = [(t, "push", (k, i)) for t, k, i in pushes]
    """한 일들: (시작한 때, 일, 블록). 무너졌을 때 무엇을 하고 있었는지 여기서 찾는다"""
    last_out: tuple[int, int] | None = None

    def pull_of(m: re.Match[str], t: float) -> dict[str, Any]:
        key = (int(m["layer"]), int(m["index"]))
        if key not in open_pull:
            open_pull[key] = {
                "layer": key[0],
                "index": key[1],
                "t": t,
                "aim": aims.pop(key, None),
                "rise0": None,
                "tilt0": None,
                "own_way_deg": None,
                "steps": [],
                "lowered": [],
                "end": "",
                "blocked": "",
            }
            pulls.append(open_pull[key])
            doing.append((t, "pull", key))
        return open_pull[key]

    for line in notes:
        tm = TIME.match(line)
        t = float(tm["t"]) if tm else 0.0
        text = line[tm.end() :] if tm else line
        if text.startswith("[참]"):
            continue  # 리허설에서만 나오는 참값과의 차: 실물에는 없다
        if FELL.search(text) and fell_t is None:
            fell_t = t
        if m := GRIP.search(text):
            pull = pull_of(m, t)
            pull["rise0"] = float(m["rise"])
            pull["tilt0"] = float(m["tilt"]) if m["tilt"] else None
        elif m := STEP.search(text):
            pull_of(m, t)["steps"].append(
                {
                    "t": t,
                    "at": float(m["at"]),
                    "run": float(m["run"]),
                    "upper": number(m["upper"]),
                    "lower": number(m["lower"]),
                    "most": float(m["most"]),
                    "rise": float(m["rise"]),
                    "said": {" → 끌려온다": "all", " → 한 블록만": "one"}.get(m["said"] or "", ""),
                }
            )
        elif m := LOWER.search(text):
            p = pull_of(m, t)
            p["lowered"].append(
                {"t": t, "low": float(m["low"]), "after": len(p["steps"]), "rise": float(m["rise"])}
            )
        elif m := OWN_WAY.search(text):
            pull_of(m, t)["own_way_deg"] = float(m["deg"])
        elif m := MISSED.search(text):
            key = (int(m["layer"]), int(m["index"]))
            pull_of(m, t)["end"] = "missed"
            open_pull.pop(key, None)  # 더 안쪽을 다시 물면 새 당기기다
        elif m := LEFT.search(text):
            key = (int(m["layer"]), int(m["index"]))
            if pulls and (pulls[-1]["layer"], pulls[-1]["index"]) == key:
                pulls[-1]["end"] = "left"
            open_pull.pop(key, None)
        elif m := OUT.search(text):
            key = (int(m["layer"]), int(m["index"]))
            pull_of(m, t)["end"] = "out"
            open_pull.pop(key, None)
            last_out = key
        elif m := SEEN.search(text):
            near = {
                "t": t,
                "read": json.loads(m["read"]),
                "move_mm": None if m["move"] is None else [float(v) for v in m["move"].split(",")],
                "instead": m["instead"] or "",
            }
            if m["what"] == "놓기":
                seen = near
                if last_out is not None:
                    doing.append((t, "place", last_out))
            else:
                aims[(int(m["tag"][:-2]), int(m["tag"][-2:]))] = near
        elif m := BLOCKED.search(text):
            pull_of(m, t)["blocked"] = m["why"]
        elif m := TOUCH.search(text):
            touch = {
                "to_layer": int(m["to_layer"]),
                "to_index": int(m["to_index"]),
                "along_mm": float(m["along"]),
                "side_mm": float(m["side"]),
                "room_mm": float(m["room"]),
                "felt": m["felt"],
            }
        elif (
            (m := PLACED.search(text))
            or (m := NOT_PLACED.search(text))
            or (m := DROPPED.search(text))
        ):
            what = "placed" if m.re is PLACED else "dropped" if m.re is DROPPED else "not-placed"
            key = (int(m["layer"]), int(m["index"]))
            laid = [p for p in places if (p["layer"], p["index"]) == key and p["end"] == "placed"]
            if what == "dropped" and laid:
                laid[-1]["end"] = (
                    "dropped"  # 놓았다고 적은 뒤에(다른 블록을 놓은 뒤일 수도 있다) 떨어진 것을 봤다
                )
            else:
                places.append(
                    {
                        "layer": key[0],
                        "index": key[1],
                        "t": t,
                        "end": what,
                        "to": [int(v) for v in m["to"].split(",")] if what == "placed" else None,
                        "seen": seen,
                        "touch": touch,
                    }
                )
            seen = touch = None
        elif (
            any(word in text.replace("앞당김", "") for word in ABOUT) and "정해 주세요" not in text
        ):
            unread.append(line)  # 서보의 앞당김은 당기기의 글이 아니다 (12-27 낮 판의 보호 정지 글)
    fell = fell_t is not None or bool(marked)
    block: tuple[int, int] | None = None
    during = ""
    if fell:
        # 표시에 하던 일이 적혀 있으면 그 일 가운데 마지막 것, 아니면 무너졌다는 글 앞의 마지막 일
        kind = marked if isinstance(marked, str) else ""
        during = kind  # 곁에서 본 것이 먼저다: 글에 그 일이 남지 않았어도 하던 일은 안다 (어느 블록인지는 모른다)
        before = [d for d in doing if (fell_t is None or d[0] <= fell_t) and kind in ("", d[1])]
        if before:
            _, during, block = max(before, key=lambda d: d[0])
        if during == "pull" and block is not None:
            next(p for p in reversed(pulls) if (p["layer"], p["index"]) == block)["end"] = "fell"
    return {
        "pulls": pulls,
        "places": places,
        "fell": fell,
        "fell_block": None if block is None else list(block),
        "fell_during": during,
        "open": [[p["layer"], p["index"]] for p in pulls if p["end"] == ""],
        "unread": unread,
    }


ENDS = {"held": "out", "left": "left", "stuck": "missed", "missed": "missed", "blocked": "missed"}
"""숫자 기록의 끝 → 글에서 읽은 끝과 같은 이름. held는 다 빼서 손에 있다, left는 위층이 끌려와(또는 곁이 두라고 해) 풀어 놓았다,
stuck은 지킴이에 서서 놓았다, missed는 못 물었거나 당기다 놓쳤다, blocked는 길이 막혀 풀어 놓았다"""
COMPARED = ("run", "upper", "lower", "most", "seen", "raised")
"""장 둘을 견줘 읽은 것 (갈래 007 `tower_grip.Step`): 못 견줬으면 비어 있다"""


def read_pulls(game: Path) -> list[dict[str, Any]] | None:
    """판 프로그램이 당기는 동안 쓴 숫자 기록(`tool/pulls.jsonl`)을 블록을 한 번 문 것마다 묶는다. 파일이 없으면 None이다
    (12-25 전의 판: 글에서 읽는다).

    묶음 하나는 글에서 읽은 당기기와 같은 칸(`steps`는 당긴 걸음들, `end`는 끝)에 더해, 물었는지(`gripped`), 문 폭(`width_mm`),
    물 때 탑 안에 있던 길이(`inside_mm`), 걸음마다 그때까지 손을 낮춘 양(`low`)과 뜬 양(`rise`)이 있다. `moves`는 문 뒤의
    줄들을 차례 그대로 둔 것이다: 당긴 걸음("step"), 도로 넣은 것("back"), 손을 낮춘 것("lower").

    빼기 전에 해 본 연습(`pull_practice`: 줄의 `mode`가 practice)은 당긴 걸음도 도로 넣은 것도 아니라 넣지 않는다. 몇 번째까지 해 봤는지
    (`practised`)와, 연습하다 끝난 물기인지(`practice_end`: 놓쳤거나 걸려서 둔 것이 밀기나 당기기 탓이 아니다)만 남긴다. 연습
    자체는 `pull_practice.table`이 읽는다."""
    file = game / "tool/pulls.jsonl"
    if not file.exists():
        return None
    pulls: list[dict[str, Any]] = []
    now: dict[str, Any] | None = None
    for line in file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (int(row["layer"]), int(row["index"]))
        if now is None or (now["layer"], now["index"]) != key or row["what"] == "grip":
            now = {
                "layer": key[0],
                "index": key[1],
                "t": float(row.get("t", 0.0)),
                "aim": None,
                "gripped": row["what"] == "grip",
                "rise0": row.get("rise") if row["what"] == "grip" else None,
                "tilt0": row.get("tilt") if row["what"] == "grip" else None,
                "width_mm": row.get("width_mm"),
                "inside_mm": row.get("inside_mm"),
                "own_way_deg": row.get("turned_deg") or None,
                "steps": [],
                "lowered": [],
                "moves": [],
                "end": "",
                "how": "",
                "blocked": "",
                "practised": 0,
                "practice_end": False,
            }
            pulls.append(now)
        what = row["what"]
        if row.get("mode") == "practice":
            now["practised"] = max(now["practised"], int(row.get("trial") or 0))
            if what != "end":
                continue
            now["practice_end"] = True
        move = {
            "what": what,
            "t": float(row.get("t", 0.0)),
            "at": float(row.get("at") or 0.0),
            **{k: row.get(k) for k in COMPARED},
            "rise": float(row.get("rise") or 0.0),
            "low": float(row.get("low") or 0.0),
        }
        if what == "step":
            move["said"] = row.get("said", "")
            now["steps"].append(move)
            now["moves"].append(move)
        elif what == "back":
            now["moves"].append(move)
        elif what == "lower":
            move["by"] = float(row.get("by") or 0.0)
            move["why"] = row.get("why", "")
            now["lowered"].append({**move, "after": len(now["steps"])})
            now["moves"].append(move)
        elif what == "end":
            now["end"] = ENDS.get(row.get("end", ""), "")
            now["how"] = row.get("end", "")
            now["blocked"] = str(row.get("why", "")) if row.get("end") == "blocked" else ""
            for k in ("reached", "to", "tripped"):
                if k in row:
                    now[k] = row[k]
            now = None  # 같은 블록을 다시 물면 새 묶음이다
    return pulls


def pushes_of(game: Path) -> list[tuple[float, int, int]]:
    """걸음 기록의 밀기들: (마지막 걸음의 때, 층, 자리)."""
    file = game / "tool/steps.jsonl"
    if not file.exists():
        return []
    rows = [json.loads(s) for s in file.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not rows:
        return []  # 밀기 전에 끝난 판: 파일은 있고 줄이 없다
    last = [b for a, b in zip(rows, [*rows[1:], {"k": 1}], strict=True) if b["k"] == 1 for b in [a]]
    return [(float(r.get("t", 0.0)), int(r["layer"]), int(r["index"])) for r in last]


def read_game(game: Path) -> dict[str, Any]:
    """판 폴더 하나의 글 기록을 읽는다. 요약 파일이 없으면(판이 끝까지 가지 못했다) 빈 것을 낸다."""
    file = game / "tool/summary.json"
    mark = game / "fell"
    marked: bool | str = (
        mark.read_text(encoding="utf-8").strip() or True if mark.exists() else False
    )
    if not file.exists():
        return {
            "pulls": [],
            "places": [],
            "fell": bool(marked),
            "fell_block": None,
            "fell_during": "",
            "open": [],
            "unread": [],
            "missing": True,
        }
    notes = json.loads(file.read_text(encoding="utf-8")).get("notes", [])
    got = {**read_notes([str(n) for n in notes], marked, pushes_of(game)), "missing": False}
    numbers = read_pulls(game)
    if numbers is not None:
        # 숫자 기록이 있으면 당기기는 거기서: 끝이 무너짐인지는 글과 표시에서 안 것을 그대로 옮긴다
        block = got["fell_block"]
        if got["fell_during"] == "pull" and block is not None:
            mine = [p for p in numbers if [p["layer"], p["index"]] == block]
            if mine:
                mine[-1]["end"] = "fell"
        got["pulls"] = numbers
        got["open"] = [[p["layer"], p["index"]] for p in numbers if p["end"] == ""]
    return got


def main() -> None:
    for folder in sys.argv[1:]:
        got = read_game(Path(folder))
        steps = sum(len(p["steps"]) for p in got["pulls"])
        print(
            f"{Path(folder).name}: 당기기 {len(got['pulls'])}번 (걸음 {steps}개), 놓기 {len(got['places'])}번,"
            f" 못 읽은 줄 {len(got['unread'])}개"
            + (
                f", 탑이 무너짐 ({got['fell_during'] or '하던 일 모름'}, {got['fell_block']})"
                if got["fell"]
                else ""
            )
            + (f", 끝을 모르는 당기기 {got['open']}" if got["open"] else "")
        )
        for p in got["pulls"]:
            said = [s["said"] for s in p["steps"] if s["said"]]
            print(
                f"  당기기 {p['layer']}층 {p['index']:+d}: 걸음 {len(p['steps'])}개, 낮춤 {len(p['lowered'])}번,"
                f" 끝 {p['end'] or '글에 없음'}{', 끌림 판정 ' + str(len(said)) + '번' if said else ''}"
            )
        for p in got["places"]:
            print(f"  놓기 {p['layer']}층 {p['index']:+d}: {p['end']} {p['to'] or ''}")
        for line in got["unread"][:5]:
            print(f"  못 읽음: {line[:150]}")


if __name__ == "__main__":
    sys.exit(main())
