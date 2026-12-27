"""실물 판 하나가 끝난 뒤의 일을 한 번에 한다 (갈래 008): 배우고 → 실물에서 해 보고 → 다시 배우는 순환의 돌아오는 쪽.

    python cycle.py add <판 폴더> [--cut] [--fell 층/자리 ...] [--stood]   # 실물 판을 장부에 올린다 (다시 올리면 고쳐 적는다)
    python cycle.py after <판 폴더> [--fell 층/자리 ...] [--stood]          # 올리고 → 학습 기록으로 옮기고 → 다음에 얻을 것을 다시 셈
    python cycle.py again                                                   # 장부 그대로 다시 옮기고 셈한다 (값 망이 새로 생겼을 때)

- 장부는 `build/008/real-runs.json`이다: 판 폴더, 물기에서 자를지(cut: 그때의 당기기 프로그램이 뒤에 바뀐 판), 밀거나 당기다
  탑을 무너뜨린 블록(fell). 무너뜨린 블록은 판 기록에서 읽는다 (`real_notes.py`: 프로그램이 다시 보고 안 것, 곁에서 표시한 것).
  --fell은 기록에 없을 때만 적는다. 당기다 끊겼는데 무너졌는지 기록에 없는 판은 올리지 않고 묻는다 (--fell이나 --stood):
  조용히 "놓았다"로 옮기면 무너진 판을 괜찮았던 판으로 배운다.
- 다음에 얻을 것은 실물 판에 쓰는 값 망으로 셈한다: `build/008/chosen-fit.txt`에 적힌 이름 (없으면 가장 새로 견준 것).
- `--folder`는 장부와 옮긴 기록을 둘 폴더다 (기본은 build/008). 리허설 기록으로 돌려 볼 때 다른 폴더를 준다.
- 옮긴 기록은 `build/008/real_tries.json`(`extract_fit.py fit --real`이 시도 `tries`를 읽는다. 판 프로그램이
  당기는 걸음을 숫자로 남긴 판(12-25부터)은 시도에 당기기 단계가 붙는다. 판 기록에서 되읽은 당기기 `pulls`와 놓기 `places`도
  같이 쓴다: 놓기는 지금은 세는 데만 쓴다), 배운 값 망이 민 판의 목록은
  `build/008/real-learned-runs.json`(`asks.py`가 읽는다), 다음에 얻을 것은 `build/008/real-wants.json`(`wants.py`)이다.
- 당기기 단계가 붙은 시도가 있으면, 고른 값 망이 그 걸음마다 골랐을 손짓을 실물이 한 손짓과 나란히 낸다 (`real_judge.pulls`.
  결과는 값 망 곁의 `real_pulls.json`): 실물에서 당기기를 값 망에 맡기기 전에 보는 기록 시험이다.
- 값 망을 다시 가르치는 것은 여기서 띄우지 않는다: 끝에 그 명령을 알려 준다. 판 뒤에는 `after.sh <판 폴더>` 한 줄이
  이 명령과 요구 목록(`asks.py`), 다시 가르치고 견주기(`loop.sh`)를 차례로 한다.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import asks
import real_judge as rj
import real_notes as rn
import real_pull

BOOK = "real-runs.json"
FLEX = "real-flex"
"""판 뒤에 기록 장에서 다시 읽은 휨을 두는 폴더 (갈래 007 `flex_again.py --out`): 있는 판은 그 휨으로 배운다"""


PULLS = "pull-practice/real"
"""실물에서 당긴 것을 트윈의 연습과 같은 꼴로 두는 폴더 (`pull_learn.py fit`에 연습 폴더들과 같이 준다)"""


def read_book(folder: Path) -> list[dict[str, Any]]:
    file = folder / BOOK
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else []


def reached(game: Path, fell: bool, during: str) -> dict[str, Any]:
    """그 판이 실물에서 목표에 다가간 만큼 (판의 요약과 걸음 기록에서 읽는다): 로봇이 밀어서 탑이 선 채 탑 위에 놓은 블록 수(사람이 밀어
    둔 블록은 빼고, 놓다가 탑이 무너졌으면 그 블록도 뺀다), 시도와 톡의 수, 탑이 선 채 끝났는지, 밀기의 판단을 누가 했는지 ("q": 배운
    값 망, "rule": 규칙)."""
    result = json.loads((game / "tool/summary.json").read_text(encoding="utf-8")).get("result", {})
    rows = [
        json.loads(s)
        for s in (game / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    learned = any(row.get("pick") is not None and row["pick"] >= 0 for row in rows)
    given = result.get("given", [])
    return {
        "placed": max(
            sum(name not in given for name in result.get("placed", [])) - (during == "place"), 0
        ),
        "tries": int(result.get("tries", 0)),
        "taps": int(result.get("taps", 0)),
        "stood": not fell,
        "by": "q" if learned else "rule",
    }


def add(
    folder: Path, game: Path, cut: bool, fell: list[str], stood: bool = False
) -> list[dict[str, Any]]:
    """판을 장부에 올린다. 같은 이름의 판이 있으면 그 줄을 고친다. fell은 "층/자리" 글들이다 (판 기록에서 읽힌 것에 더한다).
    stood는 당기다 끊긴 판에서 탑이 서 있었다는 사람의 말이다."""
    if not (game / "tool/steps.jsonl").exists():
        raise SystemExit(f"{game}: 걸음 기록(tool/steps.jsonl)이 없다")
    marks = [[int(v) for v in f.split("/")] for f in fell]
    notes = rn.read_game(game)
    if notes["fell_block"] is not None and notes["fell_during"] in ("push", "pull"):
        if notes["fell_block"] not in marks:
            marks.append(notes["fell_block"])
    unknown = [k for k in notes["open"] if k not in marks]
    if unknown and not (cut or stood):
        names = ", ".join(f"{k}층 {i:+d}" for k, i in unknown)
        raise SystemExit(
            f"{game.name}: {names} 당기기의 끝이 기록에 없다. 탑이 무너졌으면 --fell {unknown[0][0]}/{unknown[0][1]},"
            " 서 있는 채로 멈춘 것이면 --stood를 붙여 다시 올린다"
        )
    book = [r for r in read_book(folder) if Path(r["game"]).name != game.name]
    book.append(
        {
            "game": game.as_posix(),
            "cut": cut,
            "fell": marks,
            "fell_during": notes["fell_during"],
            **reached(game, bool(marks) or bool(notes["fell"]), notes["fell_during"]),
        }
    )
    book.sort(key=lambda r: Path(r["game"]).name)
    (folder / BOOK).write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")
    return book


def convert(folder: Path) -> dict[str, Any]:
    """장부의 판들을 값 망이 배우는 꼴로 옮겨 쓴다. 옮긴 수와 배운 값 망이 민 판들을 돌려준다."""
    found: list[dict[str, Any]] = []
    left_out: list[str] = []
    pulls: list[dict[str, Any]] = []
    places: list[dict[str, Any]] = []
    unread: list[str] = []
    again: list[str] = []
    files: list[tuple[Path, set[tuple[int, int]]]] = []
    for run in read_book(folder):
        game = Path(run["game"])
        flex = rj.flex_again(folder / FLEX, game.name)
        again += [game.name] if flex is not None else []
        got, skipped = rj.tries_of(game, {(a, b) for a, b in run["fell"]}, run["cut"], flex)
        found += got
        left_out += skipped
        notes = rn.read_game(game)
        # 물기에서 자르는 판은 당기기 프로그램이 지금 것과 달랐다: 당기기는 세지 않고 놓기만 센다
        pulls += [] if run["cut"] else [{"game": game.name, **p} for p in notes["pulls"]]
        places += [{"game": game.name, **p} for p in notes["places"]]
        unread += [f"{game.name}: {line}" for line in notes["unread"]]
        down = {(a, b) for a, b in run["fell"]} if run.get("fell_during") == "pull" else set()
        if not run["cut"] and (game / "tool/pulls.jsonl").exists():
            files.append((game / "tool/pulls.jsonl", down))
    # 블록의 각을 적지 않던 12-27까지의 판은 그 장에서 다시 읽어 둔 것을 쓴다
    files += [(f, set()) for f in sorted((folder / "real-pulls").glob("*.jsonl"))]
    practice = real_pull.collect(files, folder / PULLS)
    (folder / "real_tries.json").write_text(
        json.dumps(
            {
                "tries": found,
                "skipped": left_out,
                "pulls": pulls,
                "places": places,
                "unread": unread,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    learned: dict[str, int] = {}
    for t in found:
        if t["who"] == "real-q":
            learned[t["game"]] = learned.get(t["game"], 0) + 1
    (folder / "real-learned-runs.json").write_text(
        json.dumps(
            [{"game": g, "tries": n} for g, n in sorted(learned.items())], ensure_ascii=False
        ),
        encoding="utf-8",
    )
    ends: dict[str, int] = {}
    for t in found:
        ends[t["result"]] = ends.get(t["result"], 0) + 1
    return {
        "tries": len(found),
        "ends": ends,
        "skipped": left_out,
        "learned_runs": sorted(learned),
        "pull_steps": sum(len(p["steps"]) for p in pulls),
        "pull_tries": sum("pull" in t for t in found),
        "pull_practice": len(practice),
        "places": len(places),
        "unread": unread,
        "flex_again": again,
    }


def newest_fit(folder: Path) -> str:
    """실물 판에 쓰려고 고른 값 망의 이름 (`asks.chosen_fit`)."""
    return asks.chosen_fit(folder)


def games_played(folder: Path, fit: str) -> Path | None:
    """그 값 망이 둔 트윈의 견줄 판 가운데 가장 새것의 폴더 (`asks.judged`). 휨이 안 읽히게 한 판(`blind-`)은 뺀다: 실물의 보통 걸음과
    견줄 것이 아니다."""
    names = [n for n in asks.judged(fit, folder) if not n.startswith("blind-")]
    return folder / "extract-eval" / names[0] if names else None


def taught(folder: Path, fit: str) -> list[str]:
    """그 값 망이 배운 트윈 기록의 폴더들 (배울 때 `fit.json`에 적은 것 가운데 이 PC에 있는 것)."""
    note = folder / "extract-fit" / fit / "fit.json"
    if not note.exists():
        return []
    return [d for d in json.loads(note.read_text("utf-8")).get("data", []) if Path(d).exists()]


def next_round(folder: Path) -> int:
    done = [
        int(m.group(1))
        for f in folder.glob("extract-fit/v*/fit.json")
        if (m := re.match(r"v(\d+)", f.parent.name))
    ]
    return max(done, default=0) + 1


def pull_judgement(folder: Path, fit: str) -> None:
    """실물 당기기 걸음마다 그 값 망이 골랐을 손짓을 나란히 낸다 (`real_judge.pulls`. 결과는 값 망 곁의 `real_pulls.json`).
    당기기 단계가 붙은 시도가 없거나 값 망 파일이 없으면 아무것도 하지 않는다."""
    policy, tries = folder / "extract-fit" / fit / "q.npz", folder / "real_tries.json"
    if not policy.exists() or not tries.exists():
        return
    if not any("pull" in t for t in json.loads(tries.read_text(encoding="utf-8"))["tries"]):
        return
    rj.pulls(argparse.Namespace(policy=str(policy), tries=str(tries), steps=False))


def refresh(folder: Path, jobs: int) -> None:
    done = convert(folder)
    print(
        f"실물 밀기 {done['tries']}개를 옮김 ({', '.join(f'{k} {v}' for k, v in sorted(done['ends'].items()))}),"
        f" 배운 값 망이 민 판 {len(done['learned_runs'])}개, 뺀 것 {len(done['skipped'])}개"
    )
    for line in done["skipped"]:
        print(f"  뺌: {line}")
    print(
        f"판 기록에서 읽은 당기기 걸음 {done['pull_steps']}개 (당기기 단계까지 옮긴 시도 {done['pull_tries']}개),"
        f" 놓기 {done['places']}번, 못 읽은 줄 {len(done['unread'])}개."
        f" 당기기를 배우는 연습에 넣은 실물 물기 {done['pull_practice']}개 ({(folder / PULLS).as_posix()})"
    )
    for line in done["unread"][:5]:
        print(f"  못 읽음: {line[:160]}")
    fit = newest_fit(folder)
    twin = games_played(folder, fit)
    if fit and twin is None:
        print(f"{fit}이 둔 트윈의 판이 없어 다음 실물 판에서 얻을 것은 셈하지 않았다")
    if twin is not None and done["tries"]:
        import wants  # 값 망 학습 쪽 꾸러미(torch)를 읽는다: 장부만 고칠 때는 읽지 않는다

        note = wants.compute(
            str(folder / "extract-fit" / fit),
            str(folder / "real_tries.json"),
            str(twin),
            str(folder / "real-wants.json"),
            jobs,
            # 바로 문 판: 이 PC의 버릇·값 망(`straight.sh`)과 노트북이 실물 눈으로 읽으며 둔 것(`loop.sh`가 가져온다)
            straight=[str(folder / k) for k in ("extract-s0", "extract-sq", "extract-sr")],
            taught=taught(folder, fit),
        )
        print(wants.told(note))
    if fit:
        pull_judgement(folder, fit)
    n = next_round(folder)
    print(
        f"다음: 이 기록을 넣어 값 망 v{n}을 다시 가르치고 견준다 (after.sh가 이어서 한다. 따로 띄울 때는"
        f" EYES=real GATHER=0 bash loop.sh {n} --real {(folder / 'real_tries.json').as_posix()}"
        " --procs 5 --threads 1)"
    )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    for name in ("add", "after", "again"):
        p = sub.add_parser(name)
        if name != "again":
            p.add_argument("game")
            p.add_argument(
                "--cut",
                action="store_true",
                help="물기에서 자른다 (그 판의 당기기 프로그램이 뒤에 바뀌었다)",
            )
            p.add_argument(
                "--fell", nargs="*", default=[], help="탑을 무너뜨린 블록: 층/자리 (기록에 없을 때)"
            )
            p.add_argument("--stood", action="store_true", help="당기다 끊긴 판: 탑은 서 있었다")
        if name != "add":
            p.add_argument("--jobs", type=int, default=3)
        p.add_argument("--folder", default=str(asks.B), help="장부와 옮긴 기록을 둘 폴더")
    o = a.parse_args()
    folder = Path(o.folder)
    if o.what in ("add", "after"):
        book = add(folder, Path(o.game).resolve(), o.cut, o.fell, o.stood)
        fell = book[[Path(r["game"]).name for r in book].index(Path(o.game).resolve().name)]
        print(
            f"장부에 판 {len(book)}개 ({folder / BOOK})"
            + (
                f", 이 판에서 탑을 무너뜨린 블록 {fell['fell']} ({fell['fell_during'] or '사람이 적음'})"
                if fell["fell"]
                else ""
            )
        )
    if o.what in ("after", "again"):
        refresh(folder, o.jobs)


if __name__ == "__main__":
    sys.exit(main())
