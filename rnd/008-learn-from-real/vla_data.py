# pyright: reportMissingImports=false
"""밀기를 "걸음마다 (그림, 상태 숫자, 글 지시) → 움직임"으로 쓰고 읽는다. 실물과 시뮬레이션이 같은 꼴로 쓴다.

numpy와 PIL만 쓴다 (시뮬레이션 쪽 가상환경에서도 그대로 부를 수 있게). 배우는 쪽은 `vla_fit.py`이다.

디스크의 꼴 (데이터셋 폴더 하나에 밀기 하나마다 폴더 하나):

    <데이터셋>/
      dataset.json          칸 이름, 밀기 목록과 걸음 수, 고르게 맞출 평균·표준편차 (`write_index`가 쓴다)
      <밀기 이름>/
        <보는 자리>/000.png  걸음마다 한 장, RGB 8비트. 지금 보는 자리는 wrist 하나, 640 x 360
        data.npz            state (T, 9) float32, 못 읽은 칸은 NaN
                            action (T, 2) float32
        meta.json           task (글 지시, 영어 한 문장), steps, views, 그리고 쓴 쪽이 적은 것 (끝, 출처 등)
                            마지막에 쓴다: 이것이 있으면 다 쓴 밀기다

걸음 t의 그림과 상태는 그 걸음을 밀고 멈춘 뒤에 본 것이고, 움직임은 그것을 보고 다음에 할 일이다.

상태 9칸 (`STATE`): at_mm 밀대가 간 깊이, flex_mm 밀대가 휜 양, block_mm 미는 블록이 간 양,
above_mm 위층, beside_mm 옆 블록, base_mm 맨 아래쪽, below_mm 아래층이 간 양, layer 층, index 칸(-1, 0, +1).
움직임 2칸 (`ACTION`): advance_mm 다음에 더 갈 양 (그만이면 0), stop 그만이면 1.

까닭:
- png + npz: 배우는 가상환경에 pyarrow가 없고, 파일을 바로 열어 볼 수 있다.
- 640 x 360: SmolVLA가 512 x 288로 줄여 보므로 1280 x 720 원본은 크기만 크다.
- 더 갈 양은 간 깊이가 아니라 보낸 깊이의 차다: 다음에 시킬 말이 배울 것이고, 간 깊이에는 재는 잡음이 섞인다.
- 고르게 맞추기는 평균 0, 표준편차 1이다 (SmolVLA의 기본). 못 읽은 칸은 평균(0)으로 채우고 못 읽음 표시 9칸을 뒤에 붙인다.

실물 데이터셋 만들기:

    python -X utf8 vla_data.py --out <데이터셋 폴더>                    # 12-23 실물 밀기 여섯 (real_drive.json)
    python -X utf8 vla_data.py --out <모으는 데이터셋> --book <real-runs.json> --skip-in <있는 데이터셋…>
                                        # 장부의 실물 판 가운데 아직 안 든 판의 밀기를 판 폴더에서 바로, 한 대로 적어 더한다
    python -X utf8 vla_data.py --out <데이터셋 폴더> --again --teach <실물 데이터셋…> --relabel <q.npz>
                                        # 실물 밀기들의 그림에 그 값 망의 답을 붙여 새 데이터셋으로 쓴다

뒤의 둘은 판 뒤에 SmolVLA를 다시 가르치려고 있다 (`vla_again.sh`). 판의 밀기는 한 번만 모은다 (`game_episodes`: 판 폴더가 PC에서
지워져도 데이터셋에 남는다). 답 붙이기(`teach`)는 그렇게 모은 데이터셋만 읽는다: 움직임을 걸음마다 그 값 망이 그 자리에서 골랐을
손짓으로 적는다 (`real_judge.told`. 트윈에서 `vla_twin.py write --relabel`이 하는 것과 같다). 값 망이 다시 배울 때마다 실물
밀기 모두에 새로 붙인다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

F = NDArray[np.float32]

STATE = (
    "at_mm",
    "flex_mm",
    "block_mm",
    "above_mm",
    "beside_mm",
    "base_mm",
    "below_mm",
    "layer",
    "index",
)
ACTION = ("advance_mm", "stop")
SIZE = (640, 360)  # 가로, 세로
MIN_STD = 1e-3  # 표준편차가 이보다 작으면 늘 같은 칸이다 (지금은 index). 1로 나눈다

JENGA = Path("D:/Study/horilab/jenga")
DRIVE = JENGA / "build/008/real_drive.json"
GAMES = JENGA / "records/games"


def task_of(layer: int, index: int) -> str:
    """글 지시. 칸 이름은 -1 left, 0 middle, +1 right로 적는다 (왼쪽·오른쪽이 실제로 맞는지는 확인 필요: 실물 여섯은 모두 가운데)."""
    which = {-1: "left", 0: "middle", 1: "right"}[index]
    return (
        f"push the {which} block of layer {layer} out of the tower; stop if the tower above moves"
    )


@dataclass(frozen=True)
class Episode:
    """디스크의 밀기 하나. 그림은 쓸 때 읽는다."""

    folder: Path
    state: F
    action: F
    task: str
    meta: dict[str, Any]

    def __len__(self) -> int:
        return len(self.state)

    def image(self, t: int, view: str = "wrist") -> NDArray[np.uint8]:
        """걸음 t의 그림 (H, W, 3) RGB."""
        with Image.open(self.folder / view / f"{t:03d}.png") as im:
            return np.asarray(im.convert("RGB"))


def write_episode(
    folder: Path,
    images: Mapping[str, Sequence[NDArray[np.uint8]]],
    states: NDArray[Any] | Sequence[Sequence[float | None]],
    actions: NDArray[Any] | Sequence[Sequence[float]],
    task: str,
    meta: Mapping[str, Any],
) -> Path:
    """밀기 하나를 쓴다.

    images: 보는 자리 이름 → 걸음마다 한 장 (H, W, 3) RGB uint8. 크기가 다르면 `SIZE`로 줄인다 (가로세로 비는 16:9여야 한다)
    states: (T, 9) `STATE` 차례. 못 읽은 칸은 None이나 NaN
    actions: (T, 2) `ACTION` 차례. 스스로 그만둔 밀기는 마지막 줄이 (0, 1)이다. 무너지거나 끊긴 밀기는 그만 없이 끝나도 된다
    meta: json으로 쓸 수 있는 것. 적어도 source("real"이나 "sim")와 end(어떻게 끝났나)
    """
    state = np.array(states, dtype=np.float32)  # None은 NaN이 된다
    action = np.array(actions, dtype=np.float32)
    n = len(state)
    if n == 0 or state.shape != (n, len(STATE)) or action.shape != (n, len(ACTION)):
        raise ValueError(f"걸음 수나 칸 수가 다르다: 상태 {state.shape}, 움직임 {action.shape}")
    if not np.isfinite(action).all() or not np.isin(action[:, 1], (0, 1)).all():
        raise ValueError("움직임에 빈 칸이 있거나 그만 칸이 0·1이 아니다")
    if ((action[:, 1] == 1) & (action[:, 0] != 0)).any():
        raise ValueError("그만은 더 갈 양 0과 같이 적는다")
    if action[:-1, 1].any() and not meta.get("labels"):
        # 교사의 답을 걸음마다 붙인 것(labels)은 한 줄이 한 답이다: 배우는 쪽이 지나친 걸음에서도 교사는 그만이라고 답한다
        raise ValueError("그만은 마지막 걸음에만 적는다")
    if missing := {"source", "end"} - meta.keys():
        raise ValueError(f"meta에 없는 것: {sorted(missing)}")
    if not images or any(len(v) != n for v in images.values()):
        raise ValueError(
            f"그림 장 수가 걸음 수({n})와 다르다: { {k: len(v) for k, v in images.items()} }"
        )
    for view, pictures in images.items():
        for t, p in enumerate(pictures):
            wide = p.ndim == 3 and p.shape[2] == 3 and p.shape[1] * SIZE[1] == p.shape[0] * SIZE[0]
            if p.dtype != np.uint8 or not wide:
                raise ValueError(f"{view} {t}: RGB uint8 16:9가 아니다 ({p.dtype} {p.shape})")
    if folder.exists():
        raise FileExistsError(folder)

    for view, pictures in images.items():
        (folder / view).mkdir(parents=True)
        for t, p in enumerate(pictures):
            im = Image.fromarray(p)
            if im.size != SIZE:
                im = im.resize(SIZE, Image.Resampling.BOX)
            im.save(folder / view / f"{t:03d}.png")
    np.savez(folder / "data.npz", state=state, action=action)
    words = {**meta, "task": task, "steps": n, "views": list(images)}
    (folder / "meta.json").write_text(
        json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return folder


def read_episode(folder: Path) -> Episode:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with np.load(folder / "data.npz") as data:
        return Episode(folder, data["state"], data["action"], meta["task"], meta)


def read_dataset(folder: Path) -> list[Episode]:
    """다 쓴 밀기를 이름 차례로 모두 읽는다."""
    return [read_episode(p.parent) for p in sorted(folder.glob("*/meta.json"))]


@dataclass(frozen=True)
class Stats:
    """상태와 움직임을 고르게 맞추는 평균·표준편차. 시험할 밀기는 빼고 낸다."""

    state_mean: F
    state_std: F
    action_mean: F
    action_std: F

    @classmethod
    def of(cls, episodes: Sequence[Episode]) -> Stats:
        state = np.concatenate([e.state for e in episodes])
        state[:, np.isnan(state).all(axis=0)] = 0  # 한 번도 못 읽은 칸은 평균 0, 나누기 1
        action = np.concatenate([e.action for e in episodes])
        s, a = np.nanstd(state, axis=0), action.std(axis=0)
        return cls(
            np.nanmean(state, axis=0),
            np.where(s < MIN_STD, 1, s).astype(np.float32),
            action.mean(axis=0),
            np.where(a < MIN_STD, 1, a).astype(np.float32),
        )

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Stats:
        return cls(**{k: np.array(v, dtype=np.float32) for k, v in d.items()})

    def to_json(self) -> dict[str, list[float]]:
        return {k: [float(x) for x in v] for k, v in vars(self).items()}

    def state_in(self, state: F) -> F:
        """(..., 9) → (..., 18): 고르게 맞춘 9칸 (못 읽은 칸은 0) + 못 읽음 표시 9칸."""
        lost = np.isnan(state)
        z = np.where(lost, 0, (state - self.state_mean) / self.state_std)
        return np.concatenate([z, lost], axis=-1).astype(np.float32)

    def action_in(self, action: F) -> F:
        return ((action - self.action_mean) / self.action_std).astype(np.float32)

    def action_out(self, z: NDArray[Any]) -> NDArray[Any]:
        return z * self.action_std + self.action_mean


def chunk_of(action: F, t: int, n: int, alone: bool = False) -> tuple[F, NDArray[np.bool_]]:
    """걸음 t부터 n걸음의 움직임과, 모르는 칸 표시. 그만둔 뒤는 계속 그만 (0, 1)이고, 그만 없이 끊긴 뒤는 모르는 칸이다.

    alone이면 줄마다 따로 붙인 답이다 (배우는 쪽이 간 걸음에 교사가 붙인 답): 다음 줄들은 교사가 갔을 길이 아니므로 첫 걸음만 알고,
    그만이면 그 뒤도 그만이다."""
    out = np.zeros((n, action.shape[1]), dtype=np.float32)
    if alone:
        out[0] = action[t]
        if action[t, 1] == 1:
            out[1:] = (0, 1)
            return out, np.zeros(n, dtype=bool)
        return out, np.arange(n) > 0
    part = action[t : t + n]
    out[: len(part)] = part
    pad = np.zeros(n, dtype=bool)
    if len(part) < n:
        if action[-1, 1] == 1:
            out[len(part) :] = (0, 1)
        else:
            pad[len(part) :] = True
    return out, pad


def write_index(folder: Path) -> dict[str, Any]:
    """dataset.json을 쓴다. 여기 적는 평균·표준편차는 모든 밀기의 것이고, 배울 때는 배울 밀기만으로 다시 낸다."""
    episodes = read_dataset(folder)
    index = {
        "state": STATE,
        "action": ACTION,
        "image_size": SIZE,
        "episodes": {e.folder.name: len(e) for e in episodes},
        "steps": sum(len(e) for e in episodes),
        "stats": Stats.of(episodes).to_json(),
    }
    (folder / "dataset.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return index


def real_frames(game: Path) -> dict[str, list[dict[str, str]]]:
    """꼬리표 → 그때 받은 원본 장들 (찍은 차례)."""
    (table,) = (game / "camera/wrist").glob("*.csv")
    out: dict[str, list[dict[str, str]]] = defaultdict(list)
    with table.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["tag"]].append(row)
    return out


def real_episodes(out: Path) -> None:
    """2026-12-23 실물 밀기 여섯.

    그림은 `tool/NN-LL±I-KK.png`가 아니라 `camera/wrist/`의 원본을 쓴다. tool의 것은 밀대 둘레만 자르고
    걸음 번호와 읽은 눈금을 그려 넣은 확인용이라, 배우면 답이 샌다. 둘은 장 꼬리표(`tool/NN-LL±I/KK`)로 이어진다.
    걸음마다 여러 장이면 마지막 장(움직임을 정하기 바로 앞)을 쓴다.
    """
    pushes = json.loads(DRIVE.read_text(encoding="utf-8"))["pushes"]
    nth: dict[str, int] = defaultdict(int)
    frames = {g: real_frames(GAMES / g) for g in {p["game"] for p in pushes}}
    for p in pushes:
        game, steps = p["game"], p["steps"]
        nth[game] += 1
        name = f"{nth[game]:02d}-{p['layer']:02d}{p['index']:+d}"
        drawn = list((GAMES / game / "tool").glob(f"{name}-[0-9][0-9].png"))
        shots = [frames[game][f"tool/{name}/{s['k']:02d}"] for s in steps]
        taken = np.array([float(s[-1]["captured"]) for s in shots])
        late = taken - taken[0] - np.array([s["shot"] - steps[0]["shot"] for s in steps])
        if len(drawn) != len(steps) or np.abs(late).max() > 0.5:
            raise ValueError(f"{p['name']}: 장 {len(drawn)}, 걸음 {len(steps)}, 시각 차 {late}")
        pictures = []
        for s in shots:
            with Image.open(GAMES / game / "camera/wrist" / s[-1]["color"]) as im:
                pictures.append(np.asarray(im.convert("RGB")))
        sent = [s["sent_mm"] for s in steps]
        ahead = [b - a for a, b in pairwise(sent)]
        write_episode(
            out / p["name"],
            {"wrist": pictures},
            [[*(s[c] for c in STATE[:7]), p["layer"], p["index"]] for s in steps],
            [*((mm, 0) for mm in ahead), (0, 1)],
            task_of(p["layer"], p["index"]),
            {
                "source": "real",
                "end": p["verdict"],
                "game": game,
                "tag": f"tool/{name}",
                "frames": [s[-1]["color"] for s in shots],
                "sent_mm": sent,
                "exposure_us": float(shots[0][-1]["exposure_us"]),
            },
        )
        print(
            f"{p['name']}: {len(steps)}걸음, 끝 {p['verdict']}, 시각 차 최대 {np.abs(late).max():.2f} s"
        )


TAG = re.compile(r"^tool/(\d+)-(\d+)([+-]\d+)/(\d+)$")
"""판 프로그램이 밀기 걸음의 장에 붙이는 꼬리표: tool/<시도 번호>-<층><칸>/<걸음 번호>"""
CHOSEN = ("out", "dragged")
"""정책(규칙이나 값 망)이 스스로 고른 끝: 끝까지 밀림(물기로 간다)과 그만두기. 톡(tapped)은 정해진 차례에 그친 것이고, 위험과 눈의
판정(탑이 통째로 밀림, 안 닿음, 안 보임 등)은 고른 것이 아니다: 그런 밀기의 마지막 걸음에는 움직임이 없다"""
PUSH_MM = {0: 1.0, 1: 4.0}
"""값 망의 손짓 → 더 갈 양 (`extract.PUSH1`, `PUSH4`). 물기(2)와 그만두기(3)는 밀기를 끝낸다"""
NAMED = re.compile(r"^\d{4}-(\d\d)-(\d\d)_(\d\d)-(\d\d)-\d\d_")
CLOCK_S = 2.0
"""걸음 기록의 시각과 장의 찍은 시각의 차가 판 안에서 이만큼 안에 모인다 (12-23의 두 판은 0.11초, 0.42초 안이었다). 시도 사이는
이보다 훨씬 길다"""

Shots = dict[tuple[int, int, int], dict[int, list[dict[str, str]]]]


def clock_gap(rows: Sequence[Mapping[str, Any]], seen: Shots) -> float | None:
    """걸음 기록의 시각(t: 판 프로그램의 시계)과 장의 찍은 시각(captured) 사이의 차. 한 판에서는 늘 같다.

    시도 번호를 모르는 채로 낸다: 걸음마다 같은 블록·같은 걸음 번호의 장 모두와 차를 내면, 제 짝과의 차는 걸음 수만큼 한 값에
    모이고 다른 시도의 장과의 차는 흩어진다. 가장 많이 모인 `CLOCK_S` 창의 가운데 값이다. 걸음 기록에 시각이 없거나 같은 수가
    두 군데에 모이면 None이다 (그때는 번호의 차례로만 잇는다)."""
    gaps = sorted(
        float(by_k[int(row["k"])][-1]["captured"]) - float(row["t"])
        for row in rows
        if row.get("t") is not None
        for (_, layer, index), by_k in seen.items()
        if (layer, index) == (int(row["layer"]), int(row["index"])) and int(row["k"]) in by_k
    )
    if not gaps:
        return None
    ends = [bisect_right(gaps, g + CLOCK_S) for g in gaps]
    most = max(end - i for i, end in enumerate(ends))
    firsts = [i for i, end in enumerate(ends) if end - i == most]
    if gaps[firsts[-1]] - gaps[firsts[0]] > CLOCK_S:
        return None  # 같은 수가 두 군데에 모였다: 시각으로는 가르지 못한다
    return float(np.median(gaps[firsts[0] : ends[firsts[0]]]))


def fits(
    by_k: Mapping[int, Sequence[Mapping[str, str]]],
    kept: Sequence[Mapping[str, Any]],
    gap: float | None,
) -> bool:
    """한 시도의 장들(걸음 번호 → 장들)이 쓸 걸음 모두에 있고, 찍은 시각이 걸음 기록의 시각과 맞는가 (`clock_gap`)."""
    if not all(int(s["k"]) in by_k for s in kept):
        return False
    if gap is None or any(s.get("t") is None for s in kept):
        return True
    return all(
        abs(float(by_k[int(s["k"])][-1]["captured"]) - float(s["t"]) - gap) <= CLOCK_S for s in kept
    )


def game_pushes(game: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """실물 판 하나의 밀기들과, 걸음마다의 장을 잇지 못한 밀기의 까닭.

    걸음 기록(`tool/steps.jsonl`)을 걸음 번호가 1로 돌아가는 데서 밀기로 가르고, 걸음마다 그때 받은 원본 장
    (`camera/wrist/*.csv`의 줄들, 찍은 차례)을 붙인다. 둘은 장 꼬리표 `tool/NN-LL±I/KK`로 이어진다. NN은 판 프로그램이 센 시도
    번호라 걸음 기록에는 없다 (걸음 없이 끝난 시도도 번호를 쓴다): 걸음 기록의 차례대로, 같은 블록이고 번호가 앞 밀기보다 크고
    쓸 걸음의 장이 모두 있고 그 장들의 찍은 시각이 걸음 기록의 시각과 맞는(`clock_gap`에서 `CLOCK_S` 안) 가장 앞 번호를 잇는다.

    쓸 걸음(kept)은 움직임이 있는 걸음이다: 정책이 스스로 끝낸 밀기(`CHOSEN`)는 모두(마지막은 그만), 그 밖의 끝(톡, 위험, 눈의
    판정, 무너짐)은 마지막 걸음을 뺀 것이다 (그 걸음 뒤에 정책이 고른 것이 없다. 트윈에서 쓰는 것과 같다)."""
    rows = [
        json.loads(s)
        for s in (game / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    seen: Shots = defaultdict(dict)
    for table in sorted((game / "camera/wrist").glob("*.csv")):
        with table.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if m := TAG.match(row["tag"]):
                    n, layer, index, k = (int(v) for v in m.groups())
                    seen[n, layer, index].setdefault(k, []).append(row)
    gap = clock_gap(rows, seen)
    first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
    pushes: list[dict[str, Any]] = []
    lost: list[str] = []
    last = 0
    for a, b in pairwise(first):
        part = rows[a:b]
        layer, index = int(part[0]["layer"]), int(part[0]["index"])
        verdict = part[-1]["verdict"]
        kept = part if verdict in CHOSEN else part[:-1]

        n = next(
            (
                n
                for n, la, ix in sorted(seen)
                if kept
                and n > last
                and (la, ix) == (layer, index)
                and fits(seen[n, la, ix], kept, gap)
            ),
            None,
        )
        if n is None:
            why = (
                "걸음마다의 장을 못 찾았다" if kept else "걸음이 하나뿐이고 스스로 끝낸 것이 아니다"
            )
            lost.append(f"{game.name} {layer}층 {index:+d} ({len(part)}걸음, {verdict}): {why}")
            continue
        last = n
        pushes.append(
            {
                "game": game.name,
                "n": n,
                "layer": layer,
                "index": index,
                "verdict": verdict,
                "steps": part,
                "kept": len(kept),
                "shots": [seen[n, layer, index][int(s["k"])] for s in kept],
            }
        )
    return pushes, lost


def push_name(game: str, n: int, layer: int, index: int) -> str:
    """밀기의 이름: 판의 날짜와 시각, 시도 번호, 블록. 예: 1225-1030-07-09+0 (판 폴더 이름이 날짜 꼴이 아니면 그 이름을 그대로 쓴다)."""
    m = NAMED.match(game)
    when = f"{m[1]}{m[2]}-{m[3]}{m[4]}" if m else game
    return f"{when}-{n:02d}-{layer:02d}{index:+d}"


def game_episodes(out: Path, games: Sequence[Path], skip: Collection[str] = ()) -> dict[str, Any]:
    """실물 판들의 밀기를 판 폴더에서 바로 데이터셋으로 쓴다 (쓴 밀기 수, 걸음 수, 그 가운데 스스로 끝낸 밀기 수, 뺀 밀기와 까닭).

    - 밀기는 어떻게 끝났든 모은다 (톡, 위험이나 눈의 판정으로 끝난 것, 무너진 것도): 판 폴더는 PC에서 지우므로 여기서 한 번에
      모으고, 무엇을 가르칠지는 답을 붙이는 쪽이 정한다. 쓸 걸음(`game_pushes`)이 둘보다 적은 것, 걸음마다의 장을 못 이은 것은 뺀다.
    - 그림은 `camera/wrist/`의 원본 장이다 (걸음마다 여러 장이면 움직임을 정하기 바로 앞의 마지막 장. `real_episodes`와 같다).
      장의 찍은 시각이 걸음 차례와 어긋나면 꼬리표가 잘못 이어진 것이라 뺀다.
    - 움직임은 실물에서 한 대로다: 다음 걸음에 보낸 깊이의 차. 스스로 끝낸 밀기는 마지막이 그만이고, 그 밖의 끝은 그만 없이
      끝난다. 교사의 답은 `teach`가 붙인다.
    - skip에 든 판(폴더 이름)은 건너뛴다: 이미 데이터셋에 든 판이다.
    """
    done = steps = chosen = 0
    left: list[str] = []
    for game in games:
        if game.name in skip:
            continue
        if not (game / "tool/steps.jsonl").exists() or not (game / "camera/wrist").is_dir():
            left.append(f"{game.name}: 걸음 기록이나 손목 카메라 장이 없다")
            continue
        pushes, lost = game_pushes(game)
        left += lost
        for p in pushes:
            shots = p["shots"]
            part = p["steps"][: p["kept"]]
            said = f"{game.name} {p['layer']}층 {p['index']:+d} ({p['verdict']})"
            if len(part) < 2:
                left.append(f"{said}: 쓸 걸음이 하나뿐이다")
                continue
            taken = [float(s[-1]["captured"]) for s in shots]
            if any(b <= a for a, b in pairwise(taken)):
                left.append(f"{said}: 장의 찍은 시각이 걸음 차례와 다르다")
                continue
            ahead = [
                (float(b["sent_mm"]) - float(a["sent_mm"]), 0) for a, b in pairwise(p["steps"])
            ]
            pictures = []
            for s in shots:
                with Image.open(game / "camera/wrist" / s[-1]["color"]) as im:
                    pictures.append(np.asarray(im.convert("RGB")))
            write_episode(
                out / push_name(game.name, p["n"], p["layer"], p["index"]),
                {"wrist": pictures},
                [[*(s.get(c) for c in STATE[:7]), p["layer"], p["index"]] for s in part],
                [*ahead, (0, 1)] if p["verdict"] in CHOSEN else ahead,
                task_of(p["layer"], p["index"]),
                {
                    "source": "real",
                    "end": p["verdict"],
                    "game": game.name,
                    "tag": f"tool/{p['n']:02d}-{p['layer']:02d}{p['index']:+d}",
                    "frames": [s[-1]["color"] for s in shots],
                    "sent_mm": [float(s["sent_mm"]) for s in part],
                    "exposure_us": float(shots[0][-1]["exposure_us"]),
                    # 걸음 줄의 pick: 그 걸음에서 값 망이 고른 손짓 (규칙이 민 판에는 없다)
                    "who": "q"
                    if any(s.get("pick") is not None and s["pick"] >= 0 for s in part)
                    else "rule",
                },
            )
            done += 1
            steps += len(part)
            chosen += p["verdict"] in CHOSEN
    return {"pushes": done, "steps": steps, "chosen": chosen, "left": left}


def games_in(folders: Sequence[Path]) -> set[str]:
    """데이터셋들에 이미 든 실물 판의 이름 (없는 폴더는 빈 데이터셋으로 친다)."""
    return {
        str(e.meta["game"])
        for folder in folders
        if folder.exists()
        for e in read_dataset(folder)
        if e.meta.get("game")
    }


def rows_of(e: Episode) -> list[dict[str, Any]]:
    """데이터셋의 실물 밀기 하나를 걸음 기록의 줄 꼴로 되돌린다 (`real_judge.told`가 읽는 칸만): 답을 붙이는 데 판 폴더가 없어도 된다."""
    rows = []
    for t, sent in enumerate(e.meta["sent_mm"]):
        row: dict[str, Any] = {
            "k": t + 1,
            "layer": int(e.state[t, STATE.index("layer")]),
            "index": int(e.state[t, STATE.index("index")]),
            "sent_mm": float(sent),
        }
        for c, col in enumerate(STATE[:7]):
            row[col] = None if np.isnan(e.state[t, c]) else float(e.state[t, c])
        rows.append(row)
    return rows


def teach(out: Path, sources: Sequence[Path], teacher: Any, labels: str) -> dict[str, int]:
    """실물 밀기들의 그림에 교사(값 망, `senses.QPolicy`)의 답을 붙여 새 데이터셋으로 쓴다 (밀기 수, 걸음 수, 답이 바뀐 걸음 수).

    sources의 데이터셋들에서 실물 밀기(한 대로 적힌 것: `real_episodes`와 `game_episodes`가 쓴 것)를 읽어, 그림과 상태는 그대로
    두고 움직임만 걸음마다 그 값 망이 그 자리에서 골랐을 손짓으로 바꾼다 (meta의 labels에 그 값 망의 이름). 끝까지 밀려 끝난
    밀기의 마지막 걸음은 그만으로 둔다: 그 걸음은 규칙이 끝낸다 (값 망은 그 걸음에서 고르지 않는다, `real_judge.SAFETY`).
    어떻게 끝난 밀기든 답을 붙인다: 답은 실물에서 한 것이 아니라 그 그림과 읽기에서 교사가 할 것이라, 톡이나 위험으로 끊긴
    밀기의 걸음도 가르칠 수 있다. 바뀐 걸음은 한 대로와 답이 다른 걸음이다: 그만과 밀기가 바뀌었거나, 좁은 걸음과 넓은 걸음이
    바뀌었다."""
    import real_judge as rj  # 값 망 쪽: 답을 붙일 때만 읽는다

    done = steps = changed = 0
    for folder in sources:
        for e in read_dataset(folder):
            if e.meta.get("source") != "real":
                continue
            if e.meta.get("labels"):
                raise ValueError(
                    f"{e.folder}: 이미 답이 붙은 밀기다. 한 대로 적힌 데이터셋에서 읽는다"
                )
            told = [k if k in PUSH_MM else None for k in rj.told(teacher, rows_of(e))]
            if e.meta["end"] == "out":
                told[-1] = None
            did = [None if stop else int(mm >= rj.STEP_SPLIT_MM) for mm, stop in e.action]
            changed += sum(x != y for x, y in zip(did, told, strict=True))
            write_episode(
                out / e.folder.name,
                {view: [e.image(t, view) for t in range(len(e))] for view in e.meta["views"]},
                e.state,
                [(0, 1) if k is None else (PUSH_MM[k], 0) for k in told],
                e.task,
                {
                    **{k: v for k, v in e.meta.items() if k not in ("task", "steps", "views")},
                    "labels": labels,
                },
            )
            done += 1
            steps += len(e)
    return {"pushes": done, "steps": steps, "changed": changed}


def main() -> None:
    ap = argparse.ArgumentParser(description="실물 밀기를 데이터셋으로 쓴다")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--again", action="store_true", help="있는 데이터셋 폴더를 지우고 다시 쓴다")
    ap.add_argument(
        "--games", type=Path, nargs="*", default=[], help="판 폴더들 (판 폴더에서 바로 쓴다)"
    )
    ap.add_argument(
        "--book", type=Path, help="실물 판의 장부 (real-runs.json): 거기 적힌 판들을 쓴다"
    )
    ap.add_argument(
        "--skip-in",
        type=Path,
        nargs="*",
        default=[],
        help="이 데이터셋들에 이미 든 판은 건너뛴다 (--out에 이미 든 판은 늘 건너뛴다)",
    )
    ap.add_argument(
        "--teach", type=Path, nargs="*", default=[], help="이 데이터셋들의 실물 밀기에 답을 붙인다"
    )
    ap.add_argument(
        "--relabel",
        default="",
        help="--teach의 답을 낼 값 망 (q.npz): 그것이 골랐을 손짓으로 적는다",
    )
    a = ap.parse_args()
    if bool(a.teach) != bool(a.relabel) or (a.teach and (a.games or a.book)):
        raise SystemExit(
            "--teach와 --relabel은 같이 주고, 판 폴더(--games, --book)와는 같이 주지 않는다"
        )
    if a.again and a.out.exists():
        # 데이터셋 폴더만 지운다: 밀기 폴더(그림 폴더나 meta.json이 든 폴더)와 dataset.json 말고 다른 것이 있으면 지우지 않는다
        other = [
            p.name
            for p in a.out.iterdir()
            if p.name != "dataset.json"
            and not (p.is_dir() and ((p / "meta.json").exists() or (p / "wrist").is_dir()))
        ]
        if other:
            raise SystemExit(f"{a.out}: 데이터셋 폴더가 아니다 ({other[0]}이 있다). 지우지 않는다")
        shutil.rmtree(a.out)
    if a.teach:
        import senses as sn

        name = Path(a.relabel).parent.name
        done = teach(a.out, a.teach, sn.QPolicy(a.relabel), name)
        if done["pushes"]:
            write_index(a.out)
        print(
            f"실물 밀기 {done['pushes']}개, 걸음 {done['steps']}개에 교사({name})의 답을 붙임:"
            f" 한 대로와 다른 걸음 {done['changed']} → {a.out}"
        )
        return
    games = list(a.games)
    if a.book:
        games += [Path(r["game"]) for r in json.loads(a.book.read_text(encoding="utf-8"))]
    if not games:
        real_episodes(a.out)
        index = write_index(a.out)
        print(f"모두 {index['steps']}걸음 → {a.out}")
        return
    skip = games_in([*a.skip_in, a.out])
    done = game_episodes(a.out, games, skip)
    for line in done["left"]:
        print(f"  뺌: {line}")
    if done["pushes"]:
        index = write_index(a.out)
        said = f"데이터셋에는 모두 밀기 {len(index['episodes'])}, 걸음 {index['steps']}"
    else:
        said = "더한 것이 없다"
    print(
        f"새 실물 판 {len({g.name for g in games} - skip)}개에서 밀기 {done['pushes']}(스스로 끝낸 것 {done['chosen']}),"
        f" 걸음 {done['steps']}, 뺀 것 {len(done['left'])} ({said}) → {a.out}"
    )


if __name__ == "__main__":
    main()
