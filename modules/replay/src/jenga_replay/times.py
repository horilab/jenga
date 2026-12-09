"""판 뒤 숫자 (0003의 6, 9의 걸음 3의 끝 2): 판 폴더의 수 기록(moves.jsonl)에서 블록마다 걸린 시간과 그 몫을 낸다.

- 블록 하나는 앞 블록을 탑에 뗀 때(`Detach`의 답) 뒤부터 이 블록을 뗀 때까지다: 놓기가 한 번 막혀 든 채 다시 놓은 블록도
  센다 (시도 기록은 판단이 고른 시도마다라 그 다시 놓기에는 없다, 2026-12-09 시뮬레이션 판). 잰 값은 뗀 뒤 처음 오는 놓은
  시도 기록의 것이다.
- 물음마다 걸린 시간은 그 물음의 ask와 reply(또는 error) 기록 시각의 차다 (버스 시각: 시뮬레이션 판은 시뮬레이션
  시각이고 `--pace fast`면 실물보다 빠를 수 있다).
- 몫: 관절 이동(PathTo, Go, Wake, Rest), 직선(Line, GuardedLine), 보기(Look), 그리퍼(Grip), 판단(정책 물음), 사람(Lock,
  WaitUnlock, Resume), 나머지 물음(장면, 붙이기, 상태, IK …), 물음 사이(흐름의 셈과 기록, 물음이 오가는 동안).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from horilab_msgs import StepRecord

CATEGORY = {
    "PathTo": "관절 이동",
    "Go": "관절 이동",
    "Wake": "관절 이동",
    "Rest": "관절 이동",
    "Line": "직선",
    "GuardedLine": "직선",
    "Look": "보기",
    "Grip": "그리퍼",
    "JudgeRequest": "판단",
    "SelectRequest": "판단",
    "SkillRequest": "판단",
    "Lock": "사람",
    "WaitUnlock": "사람",
    "Resume": "사람",
}
ORDER = ("관절 이동", "직선", "보기", "그리퍼", "판단", "사람", "나머지 물음", "물음 사이")
MOVES_FILE = "moves.jsonl"


def read_moves(run_dir: Path) -> list[StepRecord]:
    lines = (run_dir / MOVES_FILE).read_text(encoding="utf-8").splitlines()
    return [StepRecord.model_validate_json(line) for line in lines if line.strip()]


def _attempt(rec: StepRecord) -> dict[str, Any] | None:
    body = rec.body
    if rec.phase == "ask" and rec.type == "Attempt" and isinstance(body, dict):
        return body
    return None


def block_times(records: Sequence[StepRecord]) -> list[dict[str, Any]]:
    """블록마다 {"n", "total_s", 몫마다 [s], "measured"}."""
    asks: dict[int, StepRecord] = {}
    spans: list[tuple[int, int, str]] = []  # (시작, 끝, 몫)
    ends: list[int] = []  # 떼기의 답 시각
    for rec in records:
        if rec.phase == "ask":
            asks[rec.n] = rec
        elif rec.n in asks:
            ask = asks.pop(rec.n)
            spans.append((ask.t, rec.t, CATEGORY.get(ask.type, "나머지 물음")))
            if ask.type == "Detach" and rec.phase == "reply":
                ends.append(rec.t)
    attempts = [(rec.t, body) for rec in records if (body := _attempt(rec)) is not None]
    out: list[dict[str, Any]] = []
    start = records[0].t if records else 0
    for n, end in enumerate(ends, start=1):
        parts: dict[str, float] = dict.fromkeys(ORDER, 0.0)
        busy = 0.0
        for a, b, kind in spans:
            lo, hi = max(a, start), min(b, end)
            if hi > lo:
                parts[kind] += (hi - lo) / 1000
                busy += (hi - lo) / 1000
        total = (end - start) / 1000
        parts["물음 사이"] = max(0.0, total - busy)
        later = (n < len(ends) and ends[n]) or None
        measured = next(
            (
                body.get("measured", {})
                for t, body in attempts
                if t >= end and (later is None or t < later) and body.get("outcome") == "placed"
            ),
            {},
        )
        out.append(
            {
                "n": n,
                "total_s": round(total, 2),
                **{k: round(v, 2) for k, v in parts.items()},
                "measured": measured,
            }
        )
        start = end
    return out


def table(rows: Iterable[dict[str, Any]]) -> str:
    rows = list(rows)
    head = "| 블록 | 합 [s] | " + " | ".join(ORDER) + " |"
    lines = [head, "|" + "---|" * (len(ORDER) + 2)]
    for r in rows:
        lines.append(
            f"| {r['n']} | {r['total_s']:.1f} | " + " | ".join(f"{r[k]:.1f}" for k in ORDER) + " |"
        )
    if rows:
        lines.append(
            "| 가운데 값 | "
            + f"{median(r['total_s'] for r in rows):.1f} | "
            + " | ".join(f"{median(r[k] for r in rows):.1f}" for k in ORDER)
            + " |"
        )
    return "\n".join(lines) + "\n"


def run_times(run_dir: Path, out: Path) -> list[dict[str, Any]]:
    """판 폴더 하나의 블록마다 시간을 out의 times.json, times.md로 쓴다."""
    rows = block_times(read_moves(run_dir))
    out.mkdir(parents=True, exist_ok=True)
    (out / "times.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    md = f"# 블록마다 시간: {run_dir.name}\n\n" + table(rows)
    (out / "times.md").write_text(md, encoding="utf-8")
    print(md)
    return rows
