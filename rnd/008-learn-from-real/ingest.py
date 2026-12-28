"""실물 판 폴더를 한 꼴의 시도 기록(`episode.py`)으로 옮긴다 (갈래 008, 2026-12-28).

    python ingest.py run <판 폴더...> --out <데이터셋 폴더> [--no-values]
    python ingest.py show <데이터셋 폴더>

판 프로그램(갈래 007)은 건드리지 않고, 판이 남긴 파일을 읽기만 한다.

- `game.json`: 판 이름, 띄운 때, 커밋, 끝난 방식
- `tool/steps.jsonl`: 밀기와 톡의 걸음 (한 줄에 한 걸음)
- `tool/pulls.jsonl`: 물기와 당기기의 줄 (12-25부터. 빼기 전의 연습 `mode: practice`도 여기에 있다). 없는 판은 글에서 되읽는다
- `tool/summary.json`: 시도마다 잰 것(`attempts`), 글(`notes`: 놓기, 무너짐, 쓴 모델), 곁에 물은 것(`asked`), 결과
- `moves.jsonl`: 로봇에 시킨 것과 답. 여기서는 그때 믿던 탑(`SceneSet`의 탑 묶음)만 읽는다
- `camera/<카메라>/frames.csv`: 장마다의 꼬리표와 찍은 때. 꼬리표로 장을 시도와 걸음에 잇는다
- `bus/*.mcap`: 관절 기록과 영상. 수와 길이만 센다 (파일은 옮기지 않고 판 폴더의 자리로 가리킨다)
- 표시 파일 `fresh`, `go`, `fell`

옮기며 대 보는 것 (`RunCard.checks`와 `problems`):

- 걸음 묶음이 요약의 시도, 장의 꼬리표와 같은 블록을 말하는가.
- 판이 쓴 값 망의 사본(`tool/code/q.npz`)으로 걸음마다 손짓의 값을 다시 셈해 `Chose.values`에 싣는다 (안 고른 손짓의 값은 판
  프로그램이 남기지 않는다). 다시 셈한 값이 고르는 손짓이 판의 기록과 같은지, 톡의 값이 요약에 적힌 값과 같은지 센다: 다르면
  그 모델 파일이나 읽기 코드가 그 판의 것과 다른 것이다.
- 문서(`episode.READS`)에 없는 칸은 버리지 않고 그대로 싣고 알린다.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any

import episode as ep
import real_notes as rn

Row = dict[str, Any]
Block = tuple[int, int]


class Step(ep.Step, frozen=False):
    """옮기는 동안의 걸음: 장과 벽시계를 뒤에 붙인다. 칸은 `episode.Step` 그대로이고, 쓴 파일은 그 타입으로 읽힌다."""


class Chose(ep.Chose, frozen=False):
    """옮기는 동안의 고름: 다시 셈한 값을 뒤에 붙인다."""


class Episode(ep.Episode, frozen=False):
    """옮기는 동안의 시도: 때, 믿던 탑, 앞선 시도를 뒤에 붙인다."""


TOWER = "jenga/탑"
SLOT = re.compile(r"^jenga/탑/(?P<layer>\d+)/(?P<index>[+-]?\d+)$")
ATTEMPT_TAG = re.compile(
    r"^tool/(?P<n>\d+)-(?P<layer>\d+)(?P<index>[+-]\d+)(?P<tail>-[^/]*)?/(?P<what>[^/]+)$"
)
"""밀기와 톡의 장: `tool/<시도 번호>-<층><칸>/<걸음>`이 걸음의 장이고, 나머지(영점 `…/zero`, 끝 `…/NN-end`)는 그 시도의 장이다"""
GRIP_TAG = re.compile(r"^tool/grip/(?P<layer>\d+)(?P<index>[+-]\d+)-(?P<what>.+)$")
AIM_TAG = re.compile(r"^tool/aim/(?P<what>[^-]+)-(?P<layer>\d+)(?P<index>[+-]\d+)-")
"""손을 대기 전에 가까이서 재는 장: 물기는 그 블록의 당기기에, 놓기는 놓기에 딸린다"""
SEE_TAG = re.compile(r"^tool/see/\d+-놓기")
STAND_TAG = re.compile(r"^tool/stand/(?P<name>.+)$")
"""통 위의 도구를 찾는 장: 이름은 `tool/stand.jsonl`의 본 줄(look)에 적힌 것과 같다"""
STAND_READ = {
    "deep_mm": "deep_mm",
    "short_mm": "short_mm",
    "points": "points",
    "load": "load_percent",
}
"""통 기록 줄의 칸 → `episode.READS`의 이름"""
STAND_SEEN = {
    "tilt_deg": "tool_tilt_deg",
    "yaw_deg": "tool_yaw_deg",
    "rms_mm": "rms_mm",
    "slot": "slot",
}
"""찾은 도구(seen)의 칸 → `episode.READS`의 이름. 나머지(머리 자리, 크기, 턱)는 줄 그대로 `Step.extra`에 둔다"""
STAND_ACTS: dict[str, ep.Action] = {
    "look": "look",
    "insert": "insert",
    "grip": "grip",
    "put": "release",
}
STAND_PLAIN = ("stood",)
"""손짓이 아닌 줄 (선 자리에서 잰 팔의 처짐): 걸음으로 두되 문서에 없는 줄로 알리지는 않는다"""
FAR_TAGS = ("jenga/보기/", "tool/look/")
MODEL_NOTE = re.compile(r"(?P<role>밀기|당기기)의 판단: 배운 값 망 (?P<path>\S+)")
ROLES = {"밀기": "push", "당기기": "pull"}

PUSH_READ = ("flex_mm", "block_mm", "above_mm", "beside_mm", "base_mm", "below_mm")
PUSH_KNOWN = {
    *PUSH_READ,
    *("layer", "index", "sign", "k", "sent_mm", "at_mm", "verdict", "pick", "why", "tripped"),
    *("load", "faces", "t"),
}
PULL_READ = {
    "run": "run_mm",
    "upper": "upper_mm",
    "lower": "lower_mm",
    "most": "most_mm",
    "seen": "seen",
    "raised": "raised_mm",
    "rise": "rise_mm",
    "inside_mm": "inside_mm",
    "total_mm": "total_mm",
    "turned_deg": "turned_deg",
    "tilt": "tilt_deg",
    "rolled_all": "rolled_deg",
    "rolled": "rolled_step_deg",
    "tries": "tries",
    "tried": "tried",
    "drift": "drift_mm",
    "by": "low_step_mm",
}
"""당기기 줄의 칸 → `episode.READS`의 이름"""
PULL_KNOWN = {
    *PULL_READ,
    *("what", "layer", "index", "at", "low", "width_mm", "said", "why", "end", "t", "faces"),
    *("tripped", "pick"),
}
PULL_ACTS: dict[str, ep.Action] = {
    "grip": "grip",
    "step": "pull",
    "back": "back",
    "lower": "lower",
    "square": "turn",
}
PULL_TAGS = {"back": "도로", "lower": "낮춤", "square": "돌림"}
"""당기기 줄의 종류 → 그 걸음의 장 꼬리표 (뒤에 다시 당긴 횟수가 붙는다. 당긴 걸음은 `당김<당긴 양>`이다: 갈래 007 `tower_grip`)"""
PULL_ENDS = {
    "held": "out",
    "left": "left",
    "stuck": "missed",
    "missed": "missed",
    "blocked": "missed",
    "fell": "fell",
}
WAIT_S = 3.0
"""걸음의 장은 그 줄을 쓰기 앞에 찍는다: 줄의 때보다 이만큼 뒤까지의 장을 그 걸음의 것으로 본다 (시계 차가 장마다 조금씩 다르다)"""
VALUE_TOL = 0.01
"""다시 셈한 톡의 값이 요약에 적힌 값과 같다고 보는 차: 걸음 기록의 읽기는 소수 셋째 자리까지라, 판 중에 셈한 값과 0.002쯤까지
다르다 (12-27 밤 판의 톡 여덟 개에서 가장 큰 차가 0.0018이었다)"""


def lines(file: Path) -> list[Row]:
    if not file.exists():
        return []
    return [json.loads(s) for s in file.read_text(encoding="utf-8").splitlines() if s.strip()]


def block_of(row: Mapping[str, Any]) -> Block:
    return int(row["layer"]), int(row["index"])


def number(v: Any) -> float | None:
    return None if v is None else float(v)


def is_number(v: Any) -> bool:
    return v is None or (isinstance(v, int | float) and not isinstance(v, bool))


def slot(key: Block) -> str:
    return f"{key[0]:02d}{key[1]:+d}"


def frames_of(game: Path) -> list[ep.Frame]:
    """판이 받은 장 모두 (찍은 차례)."""
    out: list[ep.Frame] = []
    for file in sorted(game.glob("camera/*/frames.csv")):
        with file.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                us = row.get("exposure_us") or ""
                out.append(
                    ep.Frame(
                        tag=row.get("tag") or "",
                        captured_s=float(row["captured"]),
                        color=row.get("color") or None,
                        depth=row.get("depth") or None,
                        infrared=row.get("infrared") or None,
                        exposure_us=float(us) if us else None,
                        camera=file.parent.name,
                    )
                )
    out.sort(key=lambda f: f.captured_s)
    return out


class Shots:
    """장을 꼬리표로 나눠 둔 것."""

    def __init__(self, frames: Sequence[ep.Frame]) -> None:
        self.all = list(frames)
        self.steps: dict[tuple[int, int], list[ep.Frame]] = defaultdict(list)
        """(시도 번호, 걸음) → 그 걸음의 장"""
        self.attempt: dict[int, list[ep.Frame]] = defaultdict(list)
        """시도 번호 → 걸음에 붙지 않은 그 시도의 장 (영점, 끝)"""
        self.where: dict[int, Block] = {}
        """시도 번호 → 꼬리표에 적힌 블록"""
        self.grip: dict[Block, list[ep.Frame]] = defaultdict(list)
        self.place: list[ep.Frame] = []
        self.far: list[ep.Frame] = []
        self.stand: dict[str, list[ep.Frame]] = defaultdict(list)
        """통 기록의 본 줄 이름 → 그 장들"""
        for f in self.all:
            if m := ATTEMPT_TAG.match(f.tag):
                n = int(m["n"])
                self.where[n] = (int(m["layer"]), int(m["index"]))
                if m["tail"] is None and m["what"].isdigit():
                    self.steps[(n, int(m["what"]))].append(f)
                else:
                    self.attempt[n].append(f)
            elif m := GRIP_TAG.match(f.tag):
                self.grip[(int(m["layer"]), int(m["index"]))].append(f)
            elif m := AIM_TAG.match(f.tag):
                if m["what"] == "놓기":
                    self.place.append(f)
                else:
                    self.grip[(int(m["layer"]), int(m["index"]))].append(f)
            elif SEE_TAG.match(f.tag):
                self.place.append(f)
            elif m := STAND_TAG.match(f.tag):
                self.stand[m["name"]].append(f)
            elif f.tag.startswith(FAR_TAGS):
                self.far.append(f)

    def pushing(self) -> list[ep.Frame]:
        return [f for v in (*self.steps.values(), *self.attempt.values()) for f in v]

    def gripping(self) -> list[ep.Frame]:
        return [f for v in self.grip.values() for f in v]


def push_parts(rows: Sequence[Row]) -> list[list[Row]]:
    """걸음 줄들을 밀기 하나씩으로 묶는다: 걸음 번호가 다시 1부터 세지거나 블록이 바뀌면 새 밀기다."""
    parts: list[list[Row]] = []
    for row in rows:
        last = parts[-1][-1] if parts else None
        if last is None or int(row["k"]) <= int(last["k"]) or block_of(row) != block_of(last):
            parts.append([])
        parts[-1].append(row)
    return parts


def pull_parts(rows: Sequence[Row]) -> list[list[Row]]:
    """당기기 줄들을 블록을 한 번 문 것마다 묶는다 (`real_notes.read_pulls`와 같은 묶음)."""
    parts: list[list[Row]] = []
    closed = True
    for row in rows:
        if closed or block_of(row) != block_of(parts[-1][-1]) or row.get("what") == "grip":
            parts.append([])
        parts[-1].append(row)
        closed = row.get("what") == "end"
    return parts


def stand_parts(rows: Sequence[Row]) -> list[list[Row]]:
    """통 기록의 줄을 시도로 나눈다. 집기는 집었는지를 적은 줄(pick)에서 끝나고, 두기는 둔 뒤에 다시 보고 옮겨 앉은 양을 적은
    줄(walk)에서 끝난다 (다시 보지 못했으면 그다음 줄 앞에서 끝난다)."""
    parts: list[list[Row]] = []
    now: list[Row] = []
    put = False
    for row in rows:
        what = row.get("what")
        after = what == "walk" or (what == "look" and "-put-" in str(row.get("tag")))
        if put and not after:
            parts.append(now)
            now, put = [], False
        now.append(row)
        if what == "put" and "ok" in row:
            put = bool(row["ok"])
        if (
            (what == "pick" and "ok" in row)
            or what == "walk"
            or (what == "put" and row.get("ok") is False)
        ):
            parts.append(now)
            now, put = [], False
    if now:
        parts.append(now)
    return parts


def rows_from_notes(pull: Mapping[str, Any]) -> list[Row]:
    """글에서 되읽은 당기기 하나(`real_notes.read_notes`)를 당기기 줄의 꼴로: 숫자 기록이 없는 판(12-25 전)에 쓴다."""
    where = {"layer": pull["layer"], "index": pull["index"]}
    rows: list[Row] = [
        {
            "what": "grip",
            **where,
            "at": 0.0,
            "rise": pull.get("rise0"),
            "tilt": pull.get("tilt0"),
            "turned_deg": pull.get("own_way_deg"),
            "t": pull.get("t"),
        }
    ]
    steps = list(pull.get("steps") or [])
    lowered = list(pull.get("lowered") or [])
    for i in range(len(steps) + 1):
        for low in lowered:
            if int(low["after"]) == i:
                rows.append(
                    {
                        "what": "lower",
                        **where,
                        "low": low["low"],
                        "rise": low["rise"],
                        "t": low["t"],
                    }
                )
        if i < len(steps):
            rows.append({"what": "step", **where, **steps[i]})
    if pull.get("end"):
        back = {v: k for k, v in PULL_ENDS.items() if k not in ("stuck", "blocked")}
        rows.append({"what": "end", **where, "end": back[pull["end"]], "t": rows[-1].get("t")})
    return rows


def scenes_of(game: Path) -> list[tuple[int, dict[str, list[float]]]]:
    """판 프로그램이 장면에 넣은 탑들: (넣은 때 [ms], "층/칸" → 자세). 넣은 차례다."""
    out: list[tuple[int, dict[str, list[float]]]] = []
    file = game / "moves.jsonl"
    if not file.exists():
        return out
    with file.open(encoding="utf-8") as f:
        for line in f:
            if '"SceneSet"' not in line:
                continue
            m = json.loads(line)
            body = m.get("body") or {}
            if m.get("phase") != "ask" or m.get("type") != "SceneSet" or body.get("group") != TOWER:
                continue
            boxes: dict[str, list[float]] = {}
            for name, box in (body.get("boxes") or {}).items():
                if s := SLOT.match(name):
                    pose = box["pose"]
                    boxes[f"{int(s['layer'])}/{int(s['index']):+d}"] = [
                        *(round(float(v), 3) for v in pose["xyz_mm"]),
                        *(round(float(v), 6) for v in pose["quat_xyzw"]),
                    ]
            out.append((int(m["t"]), boxes))
    return out


def belief_at(
    scenes: Sequence[tuple[int, dict[str, list[float]]]], at_ms: float | None
) -> ep.Belief | None:
    """그때 믿던 탑: 그때까지 장면에 넣은 것 가운데 마지막 것."""
    if at_ms is None:
        return None
    before = [s for s in scenes if s[0] <= at_ms]
    if not before:
        return None
    t, boxes = before[-1]
    return ep.Belief(at_ms=t, age_s=round((at_ms - t) / 1000.0, 1), boxes=boxes)


def models_of(game: Path, notes: Sequence[str]) -> list[ep.Model]:
    """판이 쓴 모델: 판 프로그램이 뜰 때 글로 적은 것과, 판 폴더에 남긴 그 파일의 사본."""
    out: list[ep.Model] = []
    for line in notes:
        m = MODEL_NOTE.search(line)
        if m is None or any(x.role == ROLES[m["role"]] for x in out):
            continue
        path = PureWindowsPath(m["path"])
        copy = game / "tool" / "code" / path.name
        kept = ROLES[m["role"]] == "push" and copy.exists()
        out.append(
            ep.Model(
                role=ROLES[m["role"]],
                name=path.parent.name,
                sha256=hashlib.sha256(copy.read_bytes()).hexdigest() if kept else None,
                path=m["path"],
                file=f"tool/code/{path.name}" if kept else "",
            )
        )
    return out


def mark_of(game: Path) -> bool | None:
    """새로 쌓은 탑으로 시작했나: 표시가 없으면 모른다."""
    if (game / "fresh").exists():
        return True
    return False if (game / "go").exists() else None


def tower_of(game: Path) -> str:
    """그 판의 탑 이름: 탑이 선 채로 이어 간 판(`go`)은 같은 폴더의 앞선 실물 판들을 거슬러, 새로 쌓았다고 표시한 판의 이름을 쓴다.
    그 앞이 표시 없는 판이면 거기서부터는 모른다: 이어진 줄의 맨 앞 판의 이름을 쓴다."""
    name = game.name
    if mark_of(game) is not False:
        return name
    earlier = sorted(
        (p for p in game.parent.glob("*_real-*") if p.is_dir() and p.name < game.name),
        reverse=True,
    )
    for p in earlier:
        mark = mark_of(p)
        if mark is None:
            break
        name = p.name
        if mark:
            break
    return name


def mcap_counts(file: Path) -> tuple[dict[str, int], float] | None:
    """버스 기록의 주제마다의 메시지 수와 길이 [s]. 파일 끝의 요약만 읽는다 (없으면 None: 끝까지 쓰지 못한 파일이다)."""
    from mcap.reader import make_reader

    with file.open("rb") as f:
        summary = make_reader(f).get_summary()
    if summary is None or summary.statistics is None:
        return None
    st = summary.statistics
    counts = {summary.channels[cid].topic: int(n) for cid, n in st.channel_message_counts.items()}
    return counts, (st.message_end_time - st.message_start_time) / 1e9


def goal_rows(file: Path, topic: str) -> int:
    """관절 기록에서 팔이 목표를 받은 줄의 수: 목표 각과 읽은 각이 함께 있는 로봇 상태 메시지. 팔 모형이 배우는 줄이다
    (`arm_motion.read`가 뽑는 줄과 같은 셈). 파일을 끝까지 읽는다."""
    from mcap.reader import make_reader

    n = 0
    with file.open("rb") as f:
        for _, _, m in make_reader(f).iter_messages(topics=[topic]):
            if b'"target_deg"' not in m.data:
                continue
            arm = (json.loads(m.data).get("body") or {}).get("controller") or {}
            n += bool(arm.get("target_deg") and arm.get("q_deg"))
    return n


def sizes_of(game: Path) -> dict[tuple[str, str], int]:
    """(카메라, 파일 이름) → 크기 [바이트]."""
    out: dict[tuple[str, str], int] = {}
    for cam in (game / "camera").glob("*"):
        if cam.is_dir():
            with os.scandir(cam) as it:
                for e in it:
                    out[(cam.name, e.name)] = e.stat().st_size
    return out


def valued(policy: Any, part: Sequence[Row]) -> list[tuple[list[float], int, int]]:
    """밀기 하나의 걸음마다, 그 값 망이 그 자리에서 손짓마다 매긴 값과 고를 수 있던 손짓(비트)과 그 값이 고르는 손짓. 판 중에 하는
    것과 같은 읽기와 같은 막기다 (`real_judge.told`와 같다)."""
    import numpy as np
    import real_judge as rj
    import senses as sn

    layer, index = block_of(part[0])
    doubt = float(getattr(policy, "doubt", 0.0) or 0.0)
    reads: list[list[float]] = []
    out: list[tuple[list[float], int, int]] = []
    for row in part:
        reads.append(rj.push_read({**row, "layer": layer}, rj.ends_of(policy)))
        bits = rj.mask_of(float(row["sent_mm"]), row.get("block_mm"))
        q = np.asarray(policy.values(sn.features(np.array(reads), layer, index)))
        score = q.mean(axis=0) - doubt * q.std(axis=0)
        mask = np.array([bool(bits >> k & 1) for k in range(len(score))])
        best = int(np.argmax(np.where(mask, score, -np.inf)))
        out.append(([round(float(v), 4) for v in q.mean(axis=0)], bits, best))
    return out


def policy_of(game: Path, models: Sequence[ep.Model]) -> Any | None:
    """그 판이 밀기에 쓴 값 망: 판 폴더의 사본을 읽는다 (없으면 None)."""
    push = next((m for m in models if m.role == "push" and m.file), None)
    if push is None:
        return None
    import senses as sn

    return sn.QPolicy(game / push.file)


class Ingest:
    """판 하나를 옮기는 동안의 것들."""

    def __init__(self, game: Path) -> None:
        self.game = game
        self.name = game.name
        self.shots = Shots(frames_of(game))
        self.scenes = scenes_of(game)
        self.problems: list[str] = []
        self.unknown: Counter[str] = Counter()
        """문서에 없는 칸 → 나온 줄 수"""
        self.gaps: list[float] = []
        """장을 찍은 때 − 그 걸음을 적은 때 (판 프로그램의 시계)"""
        self.gap: float | None = None

    def wall_ms(self, t_s: float | None) -> int | None:
        return None if t_s is None or self.gap is None else round((t_s + self.gap) * 1000.0)

    def stamp(self, step: ep.Step) -> None:
        """걸음의 벽시계: 마지막 장을 찍은 때이고, 장이 없으면 시계 차로 셈한다."""
        if step.frames:
            step.at_ms = round(step.frames[-1].captured_s * 1000.0)
        else:
            step.at_ms = self.wall_ms(step.t_s)

    def push_step(
        self, n: int | None, row: Row, prev: Row | None, tap: bool, model: str | None
    ) -> ep.Step:
        k = int(row["k"])
        pick = row.get("pick")
        picked = pick is not None and int(pick) >= 0
        verdict = str(row.get("verdict") or "")
        by = "rule" if not picked else "program" if tap else "q"
        read: dict[str, float | None] = {name: number(row.get(name)) for name in PUSH_READ}
        if "load" in row:
            read["load_percent"] = number(row["load"])
        extra: dict[str, Any] = {}
        for key, v in row.items():
            if key in PUSH_KNOWN:
                continue
            if is_number(v):
                read[key] = number(v)
                if key not in ep.READS:
                    self.unknown[key] += 1
            else:
                extra[key] = v
        frames = [] if n is None else list(self.shots.steps.get((n, k), []))
        t = number(row.get("t"))
        if frames and t is not None:
            self.gaps.append(frames[-1].captured_s - t)
        sent = number(row.get("sent_mm"))
        before = None if prev is None else number(prev.get("sent_mm"))
        return Step(
            k=k,
            t_s=t,
            did=ep.Did(
                action="push",
                sent_mm=sent,
                step_mm=None if sent is None or before is None else round(sent - before, 3),
                went_mm=number(row.get("at_mm")),
            ),
            read=read,
            faces={str(a): number(b) for a, b in (row.get("faces") or {}).items()},
            tripped=row.get("tripped"),
            chose=Chose(
                by=by,
                verdict=verdict,
                pick=int(pick) if picked and pick is not None else None,
                why=str(row.get("why") or ""),
                model=model if picked else None,
            ),
            frames=frames,
            extra=extra,
        )

    def pushes(
        self,
        parts: Sequence[Sequence[Row]],
        attempts: Sequence[Mapping[str, Any]] | None,
        model: str | None,
    ) -> list[tuple[ep.Episode, Sequence[Row]]]:
        """밀기와 톡의 시도들. 요약의 시도 차례가 시도 번호다 (장의 꼬리표와 같다). 걸음이 없는 시도(길이 막혔다, 자세가 없다)도
        시도로 둔다: 그 블록에 손을 못 댄 것도 그 판에서 일어난 일이다."""
        todo = list(parts)
        plan: list[tuple[int | None, Mapping[str, Any] | None, Sequence[Row]]] = []
        if attempts is None:
            # 요약이 없다 (판이 끝까지 가지 못했다): 장의 꼬리표가 말하는 번호를 걸음 묶음의 차례에 붙인다
            numbers = sorted({n for n, _ in self.shots.steps})
            fits = len(numbers) == len(todo)
            if todo and not fits:
                self.problems.append(
                    f"요약 파일이 없고, 걸음 묶음 {len(todo)}개와 장의 시도 번호 {len(numbers)}개가 맞지 않아 번호를 붙이지 못했다"
                )
            plan = [(numbers[i] if fits else None, None, part) for i, part in enumerate(todo)]
        else:
            for n, a in enumerate(attempts, 1):
                part: Sequence[Row] = []
                if int(a.get("steps") or 0) > 0 and todo:
                    if block_of(todo[0][0]) == block_of(a):
                        part = todo.pop(0)
                    else:
                        self.problems.append(
                            f"시도 {n} ({slot(block_of(a))}): 걸음 기록의 다음 묶음은 {slot(block_of(todo[0][0]))}이다"
                        )
                plan.append((n, a, part))
            for part in todo:
                self.problems.append(
                    f"요약에 없는 걸음 묶음: {slot(block_of(part[0]))} {len(part)}걸음"
                )
                plan.append((None, None, part))
        out: list[tuple[ep.Episode, Sequence[Row]]] = []
        for n, a, part in plan:
            first = a if a is not None else part[0]
            layer, index = block_of(first)
            tap = bool(a.get("tap")) if a is not None else part[-1].get("verdict") == "tapped"
            kind: ep.Kind = "tap" if tap else "push"
            if n is not None and part and self.shots.where.get(n, (layer, index)) != (layer, index):
                self.problems.append(
                    f"시도 {n}: 걸음 기록은 {slot((layer, index))}인데 장의 꼬리표는 {slot(self.shots.where[n])}이다"
                )
            steps = [
                self.push_step(n, row, part[i - 1] if i else None, tap, model)
                for i, row in enumerate(part)
            ]
            skip = ("layer", "index", "sign", "verdict", "why")
            e = Episode(
                id=f"{self.name}#{'??' if n is None else f'{n:02d}'}-{kind}",
                run=self.name,
                source="real",
                kind=kind,
                n=n,
                layer=layer,
                index=index,
                sign=None if first.get("sign") is None else int(first["sign"]),
                steps=steps,
                end=str((a or part[-1]).get("verdict") or ""),
                how=str((a or part[-1]).get("why") or ""),
                measured={} if a is None else {k: v for k, v in a.items() if k not in skip},
                frames=[] if n is None else list(self.shots.attempt.get(n, [])),
            )
            out.append((e, part))
        return out

    def pull_step(self, k: int, row: Row, prev_at: float | None) -> ep.Step:
        what = str(row.get("what") or "")
        action: ep.Action = PULL_ACTS.get(what, "other")
        if what == "step" and row.get("part") == "back":
            action = "back"  # 연습의 돌아오는 걸음
        if what == "lower" and float(row.get("by") or 0.0) < 0.0:
            action = "raise"
        read: dict[str, float | None] = {}
        extra: dict[str, Any] = {} if action != "other" else {"what": what}
        for key, v in row.items():
            if key in PULL_READ:
                read[PULL_READ[key]] = number(v)
            elif key in PULL_KNOWN:
                continue
            elif is_number(v) and key != "trial":
                read[key] = number(v)
                if key not in ep.READS:
                    self.unknown[key] += 1
            else:
                extra[key] = v
        at = number(row.get("at"))
        said = row.get("said")
        why = str(row.get("why") or row.get("act") or "")
        chose = None
        if what != "grip" and (said is not None or why or "pick" in row):
            pick = row.get("pick")
            chose = Chose(
                by="q" if pick is not None else "program",
                verdict=str(said or ""),
                pick=None if pick is None else int(pick),
                why=why,
            )
        return Step(
            k=k,
            t_s=number(row.get("t")),
            did=ep.Did(
                action=action,
                sent_mm=at,
                step_mm=None if at is None or prev_at is None else round(at - prev_at, 3),
                low_mm=number(row.get("low")),
                width_mm=number(row.get("width_mm")),
            ),
            read=read,
            faces={str(a): number(b) for a, b in (row.get("faces") or {}).items()},
            tripped=row.get("tripped") if isinstance(row.get("tripped"), bool) else None,
            chose=chose,
            extra=extra,
        )

    def pulls(
        self, parts: Sequence[Sequence[Row]], ends: Sequence[str], told: bool
    ) -> list[ep.Episode]:
        """당기기들: 블록을 한 번 문 것마다 하나. ends는 글과 표시까지 본 끝이다 (무너짐). told면 글에서 되읽은 것이다."""
        out: list[ep.Episode] = []
        nth: Counter[Block] = Counter()
        for i, part in enumerate(parts):
            key = block_of(part[0])
            nth[key] += 1
            last = part[-1] if part[-1].get("what") == "end" else None
            body = part[:-1] if last is not None else part
            steps: list[ep.Step] = []
            at: float | None = None
            for k, row in enumerate(body):
                steps.append(self.pull_step(k, row, at))
                at = number(row.get("at")) if row.get("at") is not None else at
            end = ends[i] if i < len(ends) else PULL_ENDS.get(str((last or {}).get("end")), "")
            how = "" if last is None else str(last.get("end") or "")
            if last is not None and last.get("why"):
                how += f": {last['why']}"
            measured: dict[str, Any] = {}
            if last is not None:
                skip = ("what", "layer", "index", "end")
                measured["end"] = {a: b for a, b in last.items() if a not in skip and b is not None}
            trials = [
                int(r["trial"]) for r in body if r.get("mode") == "practice" and r.get("trial")
            ]
            if trials:
                measured["practised"] = max(trials)
            if told:
                measured["from"] = (
                    "notes"  # 글에 적힌 자리수(0.1 mm)까지이고, 걸음마다의 낮춘 양과 문 폭은 없다
                )
            out.append(
                Episode(
                    id=f"{self.name}#pull-{slot(key)}-{nth[key]}",
                    run=self.name,
                    source="real",
                    kind="pull",
                    layer=key[0],
                    index=key[1],
                    steps=steps,
                    end=end,
                    how=how,
                    measured=measured,
                )
            )
            if not end:
                self.problems.append(f"끝을 모르는 당기기: {slot(key)} ({nth[key]}번째)")
        return out

    def pull_frames(self, pulls: Sequence[tuple[ep.Episode, Sequence[Row]]]) -> None:
        """문 사진을 당기기의 걸음에 잇는다. 걸음마다 그 줄이 말하는 꼬리표의 장 가운데, 앞 걸음의 장 뒤에 찍은 것을 가져간다.
        남은 장(물기 앞뒤, 겨누기)은 때가 가장 가까운 그 블록의 당기기에 붙인다."""
        used: set[int] = set()
        for e, rows in pulls:
            mine = self.shots.grip.get((e.layer, e.index), [])
            after = float("-inf")
            for step, row in zip(e.steps, rows, strict=False):
                what = str(row.get("what") or "")
                tag = row.get("tag")
                if tag is None and what == "step" and row.get("at") is not None:
                    tag = f"당김{float(row['at']):02.0f}"
                elif tag is None and what in PULL_TAGS:
                    tag = f"{PULL_TAGS[what]}{int(row.get('tries') or 0)}"
                if tag is None:
                    continue
                full = f"tool/grip/{slot((e.layer, e.index))}-{tag}"
                t = number(row.get("t"))
                until = float("inf") if t is None or self.gap is None else t + self.gap + WAIT_S
                took = [
                    f
                    for f in mine
                    if f.tag == full and id(f) not in used and after < f.captured_s <= until
                ]
                if self.gap is None:
                    took = took[:1]
                for f in took:
                    used.add(id(f))
                step.frames = took
                if took:
                    after = took[-1].captured_s
                    if t is not None:
                        self.gaps.append(took[-1].captured_s - t)
        for key, mine in self.shots.grip.items():
            same = [e for e, _ in pulls if (e.layer, e.index) == key]
            left = [f for f in mine if id(f) not in used]
            if left and not same:
                self.problems.append(
                    f"당기기 기록이 없는 블록의 문 사진: {slot(key)} {len(left)}장"
                )
            for f in left:
                near = min(same, key=lambda e: self.apart(e, f.captured_s), default=None)
                if near is not None:
                    near.frames.append(f)

    def stands(self, parts: Sequence[Sequence[Row]]) -> list[ep.Episode]:
        """통 위의 도구를 집은 시도와 도로 둔 시도. 줄마다 걸음 하나이고, 끝을 적은 줄(pick, put의 ok, walk)은 시도의 끝과 잰 것이 된다."""
        out: list[ep.Episode] = []
        nth: Counter[str] = Counter()
        for part in parts:
            kind: ep.Kind = "stow" if any(r.get("what") == "put" for r in part) else "take"
            nth[kind] += 1
            e = Episode(
                id=f"{self.name}#{kind}-{nth[kind]}",
                run=self.name,
                source="real",
                kind=kind,
                layer=0,
                index=0,
            )
            for row in part:
                what = str(row.get("what") or "")
                rest = {k: v for k, v in row.items() if k != "what"}
                if what in ("pick", "put") and "ok" in row:
                    done = "picked" if what == "pick" else "stowed"
                    e.end, e.how = (done if row["ok"] else "failed"), str(row.get("why") or "")
                    e.measured.update({k: v for k, v in rest.items() if k not in ("ok", "why")})
                    continue
                if what == "walk":
                    e.measured.update(
                        {f"{k}_mm" if k != "mm" else "walk_mm": v for k, v in rest.items()}
                    )
                    continue
                action = STAND_ACTS.get(what, "other")
                read: dict[str, float | None] = {
                    STAND_READ[k]: number(v) for k, v in rest.items() if k in STAND_READ
                }
                extra: dict[str, Any] = {} if action != "other" else {"what": what}
                extra.update(
                    {k: v for k, v in rest.items() if k not in (*STAND_READ, "tripped", "width_mm")}
                )
                frames: list[ep.Frame] = []
                if what == "look":
                    seen = row.get("seen")
                    read["found"] = 0.0 if seen is None else 1.0
                    for k, name in STAND_SEEN.items():
                        if seen is not None and k in seen:
                            read[name] = number(seen[k])
                    frames = list(self.shots.stand.get(str(row.get("tag")), []))
                elif action == "other" and what not in STAND_PLAIN:
                    self.unknown[f"stand:{what}"] += 1
                tripped = row.get("tripped")
                e.steps.append(
                    Step(
                        k=len(e.steps) + 1,
                        did=ep.Did(action=action, width_mm=number(row.get("width_mm"))),
                        read=read,
                        tripped=None if tripped is None else bool(tripped),
                        frames=frames,
                        extra=extra,
                    )
                )
            out.append(e)
        return out

    def apart(self, e: ep.Episode, at_s: float) -> float:
        """그 시도의 걸음들이 있던 때에서 at_s까지의 거리 [s]. 때를 모르면 0이다 (그 블록의 당기기가 하나뿐일 때만 맞다)."""
        times = [s.frames[-1].captured_s for s in e.steps if s.frames]
        if self.gap is not None:
            times += [s.t_s + self.gap for s in e.steps if s.t_s is not None]
        if not times:
            return 0.0
        return max(min(times) - at_s, at_s - max(times), 0.0)

    def places(self, told: Sequence[Mapping[str, Any]]) -> list[ep.Episode]:
        out: list[ep.Episode] = []
        nth: Counter[Block] = Counter()
        for p in told:
            key = (int(p["layer"]), int(p["index"]))
            nth[key] += 1
            touch = p.get("touch") or {}
            extra = {k: touch[k] for k in ("to_layer", "to_index", "felt") if k in touch}
            if p.get("to") is not None:
                extra["to"] = p["to"]
            read = {
                k: number(touch.get(k)) for k in ("along_mm", "side_mm", "room_mm") if k in touch
            }
            out.append(
                Episode(
                    id=f"{self.name}#place-{slot(key)}-{nth[key]}",
                    run=self.name,
                    source="real",
                    kind="place",
                    layer=key[0],
                    index=key[1],
                    steps=[
                        Step(
                            k=1,
                            t_s=number(p.get("t")),
                            did=ep.Did(action="place"),
                            read=read,
                            extra=extra,
                        )
                    ],
                    end=str(p.get("end") or ""),
                    measured={} if p.get("seen") is None else {"seen": p["seen"]},
                )
            )
        return out


def ingest(
    game: Path,
    tower: str | None = None,
    before: Mapping[Block, str] | None = None,
    values: bool = True,
    policy: Any = None,
) -> tuple[ep.RunCard, list[ep.Episode]]:
    """판 폴더 하나 → 표지와 시도들. before는 같은 탑의 앞선 판에서 블록마다 마지막으로 민 시도의 id다 (나와 있던 블록을 이어 빼는
    판에서 당기기가 가리킬 밀기). policy를 주면 판 폴더의 사본 대신 그 값 망으로 값을 셈한다."""
    it = Ingest(game)
    about: Row = {}
    if (game / "game.json").exists():
        about = json.loads((game / "game.json").read_text(encoding="utf-8"))
    else:
        it.problems.append("game.json이 없다")
    file = game / "tool" / "summary.json"
    summary: Row | None = json.loads(file.read_text(encoding="utf-8")) if file.exists() else None
    notes = [str(n) for n in (summary or {}).get("notes", [])]
    models = models_of(game, notes)
    push_model = next((m.name for m in models if m.role == "push"), None)

    parts = push_parts(lines(game / "tool/steps.jsonl"))
    pushed = it.pushes(
        parts, None if summary is None else summary.get("attempts") or [], push_model
    )
    if summary is None and parts:
        it.problems.append(
            "요약 파일(tool/summary.json)이 없다: 시도마다 잰 것과 놓기, 물은 것을 못 옮겼다"
        )

    told = rn.read_game(game)
    numbers = (game / "tool/pulls.jsonl").exists()
    raw = pull_parts(lines(game / "tool/pulls.jsonl"))
    if not numbers:
        raw = [rows_from_notes(p) for p in told["pulls"]]
    ends = [str(p["end"]) for p in told["pulls"]] if len(told["pulls"]) == len(raw) else []
    pulled = it.pulls(raw, ends, told=not numbers)
    pull_rows = [
        (e, [r for r in part if r.get("what") != "end"])
        for e, part in zip(pulled, raw, strict=True)
    ]
    it.gap = statistics.median(it.gaps) if it.gaps else None
    it.pull_frames(pull_rows)
    if it.gaps:
        it.gap = statistics.median(it.gaps)
    placed = it.places(told["places"])
    stood = it.stands(stand_parts(lines(game / "tool/stand.jsonl")))
    for line in told["unread"]:
        it.problems.append(f"못 읽은 글: {line[:120]}")

    # 걸음의 벽시계, 시도의 때와 믿던 탑, 앞선 시도
    last_push: dict[Block, str] = dict(before or {})
    last_out: dict[Block, str] = {}
    episodes = [e for e, _ in pushed] + pulled + placed + stood
    for e in episodes:
        for s in e.steps:
            it.stamp(s)
        times = [s.t_s for s in e.steps if s.t_s is not None]
        e.t0_s, e.t1_s = (min(times), max(times)) if times else (None, None)
    # 걸음이 없는 시도(길이 막혔다)는 때가 없다: 시도 번호의 차례로 앞 시도의 바로 뒤에 둔다
    when: dict[str, float] = {}
    clock = 0.0
    for e, _ in pushed:
        clock = e.t1_s if e.t1_s is not None else clock
        when[e.id] = e.t0_s if e.t0_s is not None else clock
    for e in (*pulled, *placed):
        when[e.id] = e.t0_s or 0.0
    # 통 기록의 줄에는 때가 없다: 그 시도의 첫 장을 찍은 때를 판 프로그램의 시계로 옮겨 차례에 끼운다. 장이 없는 시도는 앞
    # 시도의 바로 뒤에 둔다 (시계 차를 모르면 판의 맨 앞: 통의 연습은 판을 시작할 때 한다)
    clock = -1.0
    for e in stood:
        shot = next((s.frames[0].captured_s for s in e.steps if s.frames), None)
        clock = clock + 1e-3 if shot is None or it.gap is None else shot - it.gap
        when[e.id] = clock
    episodes.sort(key=lambda e: when[e.id])
    for f in it.shots.place:
        near = min(placed, key=lambda e: it.apart(e, f.captured_s), default=None)
        if near is not None:
            near.frames.append(f)
    for e in episodes:
        if e.kind in ("take", "stow"):  # 탑과 상관없는 시도: 믿던 탑도 앞선 시도도 없다
            continue
        key = (e.layer, e.index)
        start = next((s.at_ms for s in e.steps if s.at_ms is not None), None)
        if start is None and e.frames:
            start = round(e.frames[0].captured_s * 1000.0)
        if start is None:
            start = it.wall_ms(when[e.id])
        e.belief = belief_at(it.scenes, start)
        if e.kind == "push":
            last_push[key] = e.id
        elif e.kind == "pull":
            e.follows = last_push.get(key)
            if e.end == "out":
                last_out[key] = e.id
        elif e.kind == "place":
            e.follows = last_out.get(key)
    if told["fell"] and told["fell_during"] == "push" and told["fell_block"] is not None:
        mine = [e for e, _ in pushed if [e.layer, e.index] == told["fell_block"] and e.steps]
        if mine:
            mine[-1].measured["fell"] = True

    checks: dict[str, Any] = {}
    if values and policy is None:
        policy = policy_of(game, models)
    if values and policy is not None:
        steps = same = taps = tap_same = 0
        for e, part in pushed:
            if not part:
                continue
            got = valued(policy, part)
            for s, (q, bits, best) in zip(e.steps, got, strict=True):
                if s.chose is None:
                    continue
                s.chose.values, s.chose.mask = q, bits
                if s.chose.by == "q":
                    steps += 1
                    same += s.chose.pick == best
            if e.kind == "tap" and e.measured.get("value") is not None:
                q = got[-1][0]
                taps += 1
                tap_same += (
                    abs(max(q[0], q[1]) - float(e.measured["value"])) < VALUE_TOL
                    and abs(q[3] - float(e.measured.get("stop_value", q[3]))) < VALUE_TOL
                )
        checks = {"picks": steps, "picks_same": same, "taps": taps, "taps_same": tap_same}
        if same < steps or tap_same < taps:
            it.problems.append(
                f"다시 셈한 값이 판의 기록과 다르다: 고른 손짓 {same}/{steps}걸음, 톡의 값 {tap_same}/{taps}개가 같다"
                " (모델 파일이나 읽기 코드가 그 판의 것과 다르다)"
            )
    elif values and push_model is not None:
        it.problems.append(
            f"밀기의 값 망 {push_model}의 사본이 판 폴더에 없어 손짓마다의 값을 다시 셈하지 못했다"
        )
    if it.unknown:
        it.problems.append(
            "문서에 없는 칸: " + ", ".join(f"{k} ({n}줄)" for k, n in sorted(it.unknown.items()))
        )

    card = ep.RunCard(
        run=game.name,
        source="real",
        started=str(about.get("started") or ""),
        ended=str(about.get("ended") or ""),
        commits={str(k): str(v) for k, v in (about.get("commits") or {}).items()},
        models=models,
        tower=tower or tower_of(game),
        fresh=mark_of(game),
        clock_gap_s=None if it.gap is None else round(it.gap, 3),
        result=(summary or {}).get("result") or {},
        fell={
            "fell": bool(told["fell"]),
            "block": told["fell_block"],
            "during": told["fell_during"],
        },
        asked=list((summary or {}).get("asked") or []),
        records=records_of(game, it, pushed, pulled, placed, stood),
        checks=checks,
        problems=it.problems,
        episodes=len(episodes),
        steps=sum(len(e.steps) for e in episodes),
    )
    if episodes and "joints" not in card.records:
        card.problems.append("관절 기록(bus/bus.mcap)이 없거나 요약이 없다")
    return card, episodes


def records_of(
    game: Path,
    it: Ingest,
    pushed: Sequence[tuple[ep.Episode, Sequence[Row]]],
    pulled: Sequence[ep.Episode],
    placed: Sequence[ep.Episode],
    stood: Sequence[ep.Episode] = (),
) -> dict[str, ep.Record]:
    """판이 남긴 기록의 종류와 양 (`episode.KINDS`). 없는 종류는 넣지 않는다."""
    sizes = sizes_of(game)

    def frames(shots: Sequence[ep.Frame], where: str) -> ep.Record | None:
        if not shots:
            return None
        files = [(f.camera, n) for f in shots for n in (f.color, f.depth, f.infrared) if n]
        missing = sum(1 for key in files if key not in sizes)
        if missing:
            it.problems.append(f"{where}: 장 파일 {missing}개가 판 폴더에 없다")
        mb = sum(sizes.get(key, 0) for key in files) / 1e6
        return ep.Record(count=len(shots), unit="장", mb=round(mb, 1), where=where)

    def spent(episodes: Sequence[ep.Episode]) -> float:
        return round(sum((e.t1_s or 0.0) - (e.t0_s or 0.0) for e in episodes), 1)

    out: dict[str, ep.Record | None] = {}
    pushes = [e for e, _ in pushed]
    n = sum(len(e.steps) for e in pushes)
    if n:
        out["push_steps"] = ep.Record(
            count=n, unit="걸음", seconds=spent(pushes), where="tool/steps.jsonl"
        )
    n = sum(len(e.steps) for e in pulled)
    if n:
        told = any(e.measured.get("from") == "notes" for e in pulled)
        out["pull_steps"] = ep.Record(
            count=n,
            unit="걸음",
            seconds=spent(pulled),
            where="tool/summary.json" if told else "tool/pulls.jsonl",
        )
    if placed:
        out["places"] = ep.Record(count=len(placed), unit="번", where="tool/summary.json")
    out["step_frames"] = frames(it.shots.pushing(), "미는 동안의 손목 사진")
    out["grip_frames"] = frames(it.shots.gripping(), "문 사진")
    out["far_frames"] = frames(it.shots.far, "먼 보기 사진")
    if stood:
        out["tool_steps"] = ep.Record(
            count=sum(len(e.steps) for e in stood), unit="걸음", where="tool/stand.jsonl"
        )
    out["tool_frames"] = frames(
        [f for v in it.shots.stand.values() for f in v], "도구를 찾는 손목 사진"
    )
    for kind, name, topics in (
        ("joints", "bus.mcap", ("robot/horibot/state", "robot/horibot/record")),
        ("video", "video.mcap", None),
    ):
        file = game / "bus" / name
        if not file.exists():
            continue
        got = mcap_counts(file)
        if got is None:
            it.problems.append(f"bus/{name}: 파일 끝의 요약이 없어 수를 세지 못했다")
            continue
        counts, seconds = got
        count = sum(counts.values()) if topics is None else counts.get(topics[0], 0)
        if count:
            out[kind] = ep.Record(
                count=count,
                unit="메시지",
                seconds=round(seconds, 1),
                mb=round(file.stat().st_size / 1e6, 1),
                where=f"bus/{name}",
                usable=goal_rows(file, topics[0]) if kind == "joints" and topics else None,
            )
    return {k: v for k, v in out.items() if v is not None}


def before_of(dataset: Path, tower: str, run: str) -> dict[Block, str]:
    """데이터셋에 이미 옮겨 둔 같은 탑의 앞선 판들에서, 블록마다 마지막으로 민 시도."""
    out: dict[Block, str] = {}
    for folder in ep.runs_in(dataset, "real"):
        card = ep.read_card(folder)
        if card.tower != tower or card.run >= run:
            continue
        for e in ep.read_episodes(folder):
            if e.kind == "push":
                out[(e.layer, e.index)] = e.id
    return out


def run(games: Sequence[Path], dataset: Path, values: bool = True) -> list[ep.RunCard]:
    cards: list[ep.RunCard] = []
    for game in sorted(games, key=lambda g: g.name):
        t0 = time.perf_counter()
        tower = tower_of(game)
        card, episodes = ingest(game, tower, before_of(dataset, tower, game.name), values)
        mark = ep.write_run(dataset / "real" / game.name, card, episodes)
        cards.append(card)
        print(f"{game.name}: {time.perf_counter() - t0:.1f}초, 지문 {mark[:12]}")
        print(told(card, episodes))
    return cards


def told(card: ep.RunCard, episodes: Sequence[ep.Episode]) -> str:
    """판 하나를 옮긴 것을 사람이 읽는 몇 줄로."""
    kinds = Counter(e.kind for e in episodes)
    steps = Counter[str]()
    for e in episodes:
        steps[e.kind] += len(e.steps)
    names = {
        "tap": "톡",
        "push": "밀기",
        "pull": "당기기",
        "place": "놓기",
        "take": "도구 집기",
        "stow": "도구 두기",
    }
    out = [
        "  시도: "
        + (
            ", ".join(f"{names[k]} {kinds[k]}개 ({steps[k]}걸음)" for k in names if kinds[k])
            or "없음"
        )
    ]
    out.append(
        "  기록: "
        + (
            ", ".join(
                f"{ep.KINDS[k]} {r.count}{r.unit}" + (f" {r.mb:.0f} MB" if r.mb else "")
                for k, r in card.records.items()
            )
            or "없음"
        )
    )
    missing = [ep.KINDS[k] for k in ep.KINDS if k not in card.records]
    if missing:
        out.append("  없는 기록: " + ", ".join(missing))
    if card.models:
        out.append("  모델: " + ", ".join(f"{m.role} {m.name}" for m in card.models))
    c = card.checks
    if c:
        out.append(
            f"  다시 셈한 값: 고른 손짓 {c['picks_same']}/{c['picks']}걸음, 톡의 값 {c['taps_same']}/{c['taps']}개가 판의 기록과 같다"
        )
    belief = sum(1 for e in episodes if e.belief is not None)
    out.append(
        f"  믿던 탑이 붙은 시도 {belief}/{len(episodes)}개, 탑 {card.tower[:19]}, 시계 차 {card.clock_gap_s}"
    )
    out += [f"  문제: {p}" for p in card.problems]
    return "\n".join(out)


def show(dataset: Path) -> None:
    for folder in ep.runs_in(dataset, "real"):
        card = ep.read_card(folder)
        print(f"{card.run}: 지문 {ep.fingerprint(folder)[:12]}")
        print(told(card, list(ep.read_episodes(folder))))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="실물 판 폴더를 한 꼴의 시도 기록으로 옮긴다")
    sub = p.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run", help="판 폴더들을 옮긴다")
    r.add_argument("games", nargs="+", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--no-values", action="store_true", help="값 망의 값을 다시 셈하지 않는다")
    s = sub.add_parser("show", help="옮겨 둔 판들을 보인다")
    s.add_argument("dataset", type=Path)
    o = p.parse_args(argv)
    if o.do == "run":
        run(o.games, o.out, not o.no_values)
    else:
        show(o.dataset)


if __name__ == "__main__":
    sys.exit(main())
