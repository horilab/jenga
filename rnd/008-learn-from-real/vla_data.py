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

    python -X utf8 vla_data.py --out <데이터셋 폴더>
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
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


def main() -> None:
    ap = argparse.ArgumentParser(description="실물 밀기 여섯을 데이터셋으로 쓴다")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--again", action="store_true", help="있는 데이터셋 폴더를 지우고 다시 쓴다")
    a = ap.parse_args()
    if a.again and (a.out / "dataset.json").exists():
        shutil.rmtree(a.out)
    real_episodes(a.out)
    index = write_index(a.out)
    print(f"모두 {index['steps']}걸음 → {a.out}")


if __name__ == "__main__":
    main()
