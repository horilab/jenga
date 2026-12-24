"""실물 판 하나가 끝난 뒤의 일을 한 번에 한다 (갈래 008): 배우고 → 실물에서 해 보고 → 다시 배우는 순환의 돌아오는 쪽.

    python cycle.py add <판 폴더> [--cut] [--fell 층/자리 ...]    # 실물 판을 장부에 올린다 (같은 판을 다시 올리면 고쳐 적는다)
    python cycle.py after <판 폴더> [--fell 층/자리 ...]           # 올리고 → 학습 기록으로 옮기고 → 다음에 얻을 것을 다시 셈한다
    python cycle.py again                                          # 장부 그대로 다시 옮기고 셈한다 (값 망이 새로 생겼을 때)

- 장부는 `build/008/real-runs.json`이다: 판 폴더, 물기에서 자를지(cut: 그때의 당기기 프로그램이 뒤에 바뀐 판), 당기다 무너진
  블록(fell: 판 기록에 없어 사람이 적는다).
- 옮긴 기록은 `build/008/real_tries.json`(`extract_fit.py fit --real`과 `night.sh value`가 밀기 시도 `tries`를 읽는다. 판의 글
  기록에서 되읽은 당기기 `pulls`와 놓기 `places`도 같이 쓴다: 지금은 세는 데만 쓴다), 배운 값 망이 민 판의 목록은
  `build/008/real-learned-runs.json`(`asks.py`가 읽는다), 다음에 얻을 것은 `build/008/real-wants.json`(`wants.py`)이다.
- 값 망을 다시 가르치는 것은 여기서 띄우지 않는다: 끝에 그 명령을 알려 준다 (이 PC의 일꾼 수는 띄우는 쪽이 정한다).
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

BOOK = "real-runs.json"


def read_book(folder: Path) -> list[dict[str, Any]]:
    file = folder / BOOK
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else []


def add(folder: Path, game: Path, cut: bool, fell: list[str]) -> list[dict[str, Any]]:
    """판을 장부에 올린다. 같은 이름의 판이 있으면 그 줄을 고친다. fell은 "층/자리" 글들이다."""
    if not (game / "tool/steps.jsonl").exists():
        raise SystemExit(f"{game}: 걸음 기록(tool/steps.jsonl)이 없다")
    marks = [[int(v) for v in f.split("/")] for f in fell]
    book = [r for r in read_book(folder) if Path(r["game"]).name != game.name]
    book.append({"game": game.as_posix(), "cut": cut, "fell": marks})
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
    for run in read_book(folder):
        game = Path(run["game"])
        got, skipped = rj.tries_of(game, {(a, b) for a, b in run["fell"]}, run["cut"])
        found += got
        left_out += skipped
        notes = rn.read_game(game)
        # 물기에서 자르는 판은 당기기 프로그램이 지금 것과 달랐다: 당기기는 세지 않고 놓기만 센다
        pulls += [] if run["cut"] else [{"game": game.name, **p} for p in notes["pulls"]]
        places += [{"game": game.name, **p} for p in notes["places"]]
        unread += [f"{game.name}: {line}" for line in notes["unread"]]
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
        "places": len(places),
        "unread": unread,
    }


def newest_fit(folder: Path) -> str:
    """가장 새로 배운 값 망 가운데 견준 판이 있는 것의 이름 (없으면 빈 글)."""
    fits = sorted(
        folder.glob("extract-fit/*/fit.json"), key=lambda f: f.stat().st_mtime, reverse=True
    )
    return next(
        (
            f.parent.name
            for f in fits
            if (folder / "extract-eval" / f.parent.name / "summary.json").exists()
        ),
        "",
    )


def next_round(folder: Path) -> int:
    done = [
        int(m.group(1))
        for f in folder.glob("extract-fit/v*/fit.json")
        if (m := re.match(r"v(\d+)", f.parent.name))
    ]
    return max(done, default=0) + 1


def refresh(folder: Path, jobs: int) -> None:
    done = convert(folder)
    print(
        f"실물 밀기 {done['tries']}개를 옮김 ({', '.join(f'{k} {v}' for k, v in sorted(done['ends'].items()))}),"
        f" 배운 값 망이 민 판 {len(done['learned_runs'])}개, 뺀 것 {len(done['skipped'])}개"
    )
    for line in done["skipped"]:
        print(f"  뺌: {line}")
    print(
        f"글 기록에서 되읽은 당기기 걸음 {done['pull_steps']}개, 놓기 {done['places']}번,"
        f" 못 읽은 줄 {len(done['unread'])}개"
    )
    for line in done["unread"][:5]:
        print(f"  못 읽음: {line[:160]}")
    fit = newest_fit(folder)
    if fit and done["tries"]:
        import wants  # 값 망 학습 쪽 꾸러미(torch)를 읽는다: 장부만 고칠 때는 읽지 않는다

        note = wants.compute(
            str(folder / "extract-fit" / fit),
            str(folder / "real_tries.json"),
            str(folder / "extract-eval" / fit),
            str(folder / "real-wants.json"),
            jobs,
        )
        print(wants.told(note))
    n = next_round(folder)
    print(
        f"다음 바퀴: bash night.sh value {n} {n}   (실물 밀기가 든 기록으로 값 망을 다시 가르치고 견준다)"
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
            p.add_argument("--fell", nargs="*", default=[], help="당기다 탑이 무너진 블록: 층/자리")
        if name != "add":
            p.add_argument("--jobs", type=int, default=3)
    o = a.parse_args()
    folder = asks.B
    if o.what in ("add", "after"):
        book = add(folder, Path(o.game).resolve(), o.cut, o.fell)
        print(f"장부에 판 {len(book)}개 ({folder / BOOK})")
    if o.what in ("after", "again"):
        refresh(folder, o.jobs)


if __name__ == "__main__":
    sys.exit(main())
