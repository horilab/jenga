"""빼기 환경의 연습 기록에서 손짓의 값을 배운다 (갈래 008).

기록(`extract.py run`)은 여러 버릇과 앞선 정책이 고른 걸음들이다. 걸음마다 (읽은 것에서 만든 칸, 고른 손짓, 그 뒤로 받은 점수)를 뽑아
값 망 Q(칸, 손짓)을 맞춘다. 정책은 고를 수 있는 손짓 가운데 값이 가장 큰 것을 고른다 (`senses.QPolicy`).

- mc: 값의 과녁이 그 걸음 뒤로 실제로 받은 점수다. 기록을 모은 쪽이 그 뒤를 이어 갔을 때의 값이라, 가장 큰 것을 고르면 기록을 모은
  쪽보다 한 걸음 나아진다. 과녁이 흔들리지 않아 기록이 적을 때 먼저 쓴다.
- fqi: 과녁이 점수 + 다음 걸음에서 가장 큰 값이다 (적합 Q 반복). mc로 맞춘 망에서 시작한다. 기록에 없는 손짓의 값이 부풀 수 있어
  망 여럿을 두고, 고를 때 그 흩어짐을 뺄 수 있게 한다.
- iql: 다음 걸음의 값을 "기록에 있는 손짓들 가운데 좋은 쪽"으로 둔다 (Kostrikov 2021, implicit Q-learning). 상태의 값 V를 따로
  두고, 기록의 손짓에서 Q가 낸 값의 위쪽 기댓값(expectile `--tau`)에 맞춘다. 기록에 없는 손짓의 값을 과녁에 쓰지 않아, 기록이 적을
  때 fqi처럼 값이 끝없이 부풀지 않는다 (12-24 시도 884개: fqi는 흩어짐을 안 빼면 과녁 평균이 되풀이마다 올랐다).

읽기의 잡음은 기록의 참값에 여기서 새로 섞는다 (시도마다 `--draws`번): 같은 판을 다르게 읽은 것들이 된다.

`--pulled <폴더>`면 물기부터는 실물 판 프로그램이 당긴다고 두고 배운다: 시도를 물기에서 자르고, 끝은 그 프로그램의 법으로 같은 탑에서 다시
당겨 본 것(`pull_ways.py again`이 적는다)으로 바꾼다. 실물에서 당기는 것은 값 망이 아니라 그 프로그램이라, 밀기의 값도 그 뒤를 봐야 맞는다.

`--ends`면 위층이 간 양을 끝면이 보이는 층만으로 읽은 값으로 배운다 (`senses.Ends`): 트윈의 시도는 기록의 블록 자세에서 그 눈으로
다시 읽고, 실물 시도는 걸음 기록의 블록마다 읽은 값에서 같은 셈으로 낸 줄(`reads_ends`)을 쓴다. 값 망 파일에 그 눈으로 배웠다고
적혀(`ends`), 쓰는 쪽(트윈의 견줌과 실물 판 프로그램)이 같은 읽기를 넣는다.

    python extract_fit.py fit <기록 폴더>... --out <폴더> [--how mc|fqi]
    python extract_fit.py real <npz> <길 파일>      # 12-23 실물 밀기 여섯의 걸음 기록에 대 본다
"""

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import senses as sn
import track
from numpy.typing import NDArray

F = NDArray[np.float64]
ACTIONS = 9
PUSH1, PUSH4, GRIP, LEAVE = 0, 1, 2, 3
NAMES = ("1mm", "4mm", "물기", "그만", "당김", "낮춤", "높임", "멀리", "놓기")


def part_files(folders: list[str]) -> list[Path]:
    return [
        p
        for folder in folders
        for p in sorted(Path(folder).rglob("part-*.npz"))
        if not p.name.endswith(".tmp.npz")
    ]


def digest_of(folders: list[str]) -> tuple[int, str]:
    """쓴 기록의 조각 수와 지문 (조각의 자리와 크기로 낸다: 같은 기록 묶음인지 알아보는 데 쓴다)."""
    import hashlib

    files = part_files(folders)
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.parent.name}/{p.name}:{p.stat().st_size}\n".encode())
    return len(files), h.hexdigest()


def keys_of(folders: list[str]) -> list[str]:
    """시도마다의 열쇠 (`read_parts`와 같은 차례)."""
    keys: list[str] = []
    for p in part_files(folders):
        with np.load(p) as z:
            keys += [sn.try_key(p, i) for i in range(len(z["first"]) - 1)]
    return keys


def pulled_ends(folders: list[str]) -> dict[str, dict[str, Any]]:
    """물기마다 실물 판 프로그램의 법으로 다시 당긴 끝 (`pull_ways.py again`이 쓴 `ends-*.jsonl`들): 열쇠 → 끝과 끌린 양."""
    ends: dict[str, dict[str, Any]] = {}
    for file in sorted(f for folder in folders for f in Path(folder).glob("ends-*.jsonl")):
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.endswith("}"):  # 쓰는 중인 줄
                continue
            got = json.loads(line)
            ends[got["key"]] = {"result": got["result"], "over_mm": got["over_mm"]}
    return ends


def handed_over(
    rows: F, meta: dict[str, Any], cols: tuple[str, ...], ends: dict[str, dict[str, Any]], key: str
) -> tuple[F, dict[str, Any]] | None:
    """물기부터는 실물 판 프로그램이 하는 시도로: 물기를 마지막 손짓으로 자르고 끝을 바꾼다. 물기를 고르지 않은 시도, 손이 들어갈 자리가
    없던 물기, 이미 그 프로그램이 당긴 시도(적어 둔 것의 `program`)는 끝이 그대로다. 아직 다시 당겨 보지 않은 것은 None이다
    (배우지 않는다)."""
    grip = np.flatnonzero(rows[1:, cols.index("action")] == GRIP)
    if not len(grip):
        return rows, meta
    if meta["result"] != "no-room" and not meta.get("program"):
        if key not in ends:
            return None
        meta = {**meta, **ends[key]}
    return rows[: int(grip[0]) + 2], meta


def read_parts(folders: list[str]) -> tuple[list[F], list[dict[str, Any]], tuple[str, ...]]:
    """폴더들의 조각에서 시도마다의 참값 줄들과 적어 둔 것. 블록 자세는 읽지 않는다."""
    rows: list[F] = []
    meta: list[dict[str, Any]] = []
    cols: tuple[str, ...] = ()
    for p in part_files(folders):
        with np.load(p) as z:
            all_rows, first = z["rows"].astype(np.float64), z["first"]
            cols = tuple(json.loads(str(z["cols"])))
            meta += json.loads(str(z["meta"]))
        rows += [all_rows[first[i] : first[i + 1]] for i in range(len(first) - 1)]
    return rows, meta, cols


def read_seen(folders: list[str]) -> list[F]:
    """폴더들의 조각에서 시도마다, 걸음마다 블록이 미는 쪽으로 간 양 (걸음, 블록) [mm]. 탑에 없는 블록은 nan이다.

    끝면 층만 읽는 눈(`senses.Ends`)에 줄 참값이다. 블록 자세(돌림판을 돌린 뒤에도 처음 틀로 되돌려 적혀 있다)를 첫 줄(손대기
    전)에 견줘 낸다. 차례는 `read_parts`와 같다."""
    out: list[F] = []
    for p in part_files(folders):
        with np.load(p) as z:
            if "poses" not in z:
                raise ValueError(
                    f"{p}에 블록 자세가 없다: 끝면 층만 읽는 눈으로는 이 기록을 못 읽는다"
                )
            poses, first = z["poses"], z["first"]
            meta = json.loads(str(z["meta"]))
        for i, m in enumerate(meta):
            part = poses[first[i] : first[i + 1]].astype(np.float64)
            if not len(part):
                out.append(np.zeros((0, len(sn.ORDER))))
                continue
            gone = (part[:, :, :3] - part[:1, :, :3]) @ np.array(m["u"], dtype=np.float64) * 1e3
            gone[np.abs(part[:, :, 3:]).sum(axis=2) == 0.0] = np.nan
            out.append(gone)
    return out


def one(job: tuple[Any, ...]) -> dict[str, Any]:
    """시도 하나에서 걸음들을 뽑는다: 읽기를 draws번 새로 뽑아 칸을 만든다.

    job은 (참값 줄들, 적어 둔 것, 칸 이름, draws, 씨앗, 점수)이고, 일곱째로 블록마다 간 양(`read_seen`)을 주면 위층을 끝면이 보이는
    층만으로 읽는다 (`senses.Ends`. 다른 칸의 읽기는 한 숫자도 달라지지 않는다). 여덟째는 휨이 안 읽히는 읽기로 뽑는 몫이다: 그 읽기는
    시도 내내 휨이 비고, 다른 숫자는 그대로다."""
    rows, meta, cols, draws, seed, reward, *more = job
    gone: F | None = more[0] if more else None
    share = float(more[1]) if len(more) > 1 else 0.0
    c = cols.index
    steps = len(rows) - 1
    acts = rows[1:, c("action")].astype(np.int64)
    masks = rows[:, c("mask")].astype(np.int64)
    end = reward.end(meta["result"], meta["over_mm"])
    r = np.full(steps, reward.look)
    r[-1] += end
    g = np.cumsum(r[::-1])[::-1]
    xs, nxt = [], []
    for d in range(draws):
        ends = None
        if gone is not None:
            ends = sn.Ends(
                np.random.default_rng([seed, d, 1]), sn.ORDER, ~np.isnan(gone[0]), meta["layer"]
            )
        reads = sn.Senses(
            np.random.default_rng([seed, d]),
            eyes=meta.get("read_eyes", "twin"),
            ends=ends,
            blind=bool(np.random.default_rng([seed, d, 2]).random() < share),
        ).read(rows, cols, gone)
        f = np.stack(
            [sn.features(reads[: t + 1], meta["layer"], meta["place"]) for t in range(steps + 1)]
        )
        xs.append(f[:-1])
        nxt.append(f[1:])
    done = np.zeros(steps, dtype=np.bool_)
    done[-1] = True
    return {
        "x": np.concatenate(xs),
        "nx": np.concatenate(nxt),
        "a": np.tile(acts, draws),
        "r": np.tile(r, draws),
        "g": np.tile(g, draws),
        "done": np.tile(done, draws),
        "mask": np.tile(masks[:-1], draws),
        "nmask": np.tile(masks[1:], draws),
        "known": np.ones(steps * draws, dtype=np.bool_),
    }


def real_items(
    path: str, times: int, reward: sn.Reward, ends: bool = False, handed: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """실물 밀기(`real_judge.py tries`가 쓴 파일)를 걸음 묶음으로 (묶음들, 적어 둔 것들).

    읽기는 실물에서 잰 그대로 쓰고 새로 뽑지 않는다: times번 되풀이해 무게만 준다 (트윈의 시도는 읽기를 draws번 새로 뽑는다).
    끝 점수는 실물의 끝에서 온다. 물기에서 자른 시도("cut": 손짓이 읽기보다 하나 적다)는 끝이 없다: 끝 점수를 모르는 걸음이라
    (known이 False) 끝 점수에 맞추는 첫 단계에서는 빼고, 다음 걸음의 값을 이어 받는 단계에서만 쓴다.
    씨앗은 음수로 적는다: 떼어 두는 탑에 들지 않고 늘 배우는 쪽에 든다.
    ends면 위층을 끝면이 보이는 층만으로 읽은 줄(`reads_ends`)을 쓴다: 없는 파일(앞서 만든 것)이면 다시 만들라고 멈춘다.
    handed면 물기를 마지막 손짓으로 자른다 (`handed_over`): 그 뒤는 실물 판 프로그램이 당긴 것이라 끝은 그대로다."""
    book = json.loads(Path(path).read_text(encoding="utf-8"))["tries"]
    items: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for i, p in enumerate(book):
        if ends and "reads_ends" not in p:
            raise ValueError(
                f"{path}에 끝면 층만 읽은 줄(reads_ends)이 없다: real_judge.py tries(판 뒤에는 cycle.py after)로 다시 만든다"
            )
        reads = np.array(p["reads_ends" if ends else "reads"], dtype=np.float64)
        f = np.stack(
            [sn.features(reads[: t + 1], p["layer"], p["index"]) for t in range(len(reads))]
        )
        masks = np.array(p["masks"], dtype=np.int64)
        steps = len(p["actions"])
        ended = steps == len(reads)
        if handed and GRIP in p["actions"]:
            steps = p["actions"].index(GRIP) + 1
        r = np.full(steps, reward.look)
        done = np.zeros(steps, dtype=np.bool_)
        nxt, nmask = f[1 : steps + 1], masks[1 : steps + 1]
        if ended:
            r[-1] += reward.end(p["result"], p["over_mm"])
            done[-1] = True
            if len(nxt) < steps:
                nxt, nmask = np.concatenate([nxt, f[-1:]]), np.concatenate([nmask, masks[-1:]])
        items.append(
            {
                "x": np.tile(f[:steps], (times, 1)),
                "nx": np.tile(nxt, (times, 1)),
                "a": np.tile(np.array(p["actions"][:steps], dtype=np.int64), times),
                "r": np.tile(r, times),
                "g": np.tile(np.cumsum(r[::-1])[::-1], times),
                "done": np.tile(done, times),
                "mask": np.tile(masks[:steps], times),
                "nmask": np.tile(nmask, times),
                "known": np.full(steps * times, ended),
            }
        )
        meta.append(
            {
                "seed": -1 - i,
                "real": True,
                "who": p["who"],
                "game": p["game"],
                "layer": p["layer"],
                "place": p["index"],
                "result": p["result"],
                "over_mm": p["over_mm"],
            }
        )
    return items, meta


def dataset(
    folders: list[str],
    draws: int,
    jobs: int,
    reward: sn.Reward,
    real: str = "",
    times: int = 0,
    eyes: str = "twin",
    ends: bool = False,
    blind: float = 0.0,
    pulled: list[str] | None = None,
) -> dict[str, Any]:
    """pulled를 주면 물기부터는 실물 판 프로그램이 당긴 끝으로 배운다 (`handed_over`). eyes가 "real"이면 옆에서 보지 않고 바로 문 시도(실물 판 프로그램의 차례, 적어 둔 것의 `straight`)의 당기기 단계를 실물 판
    프로그램의 눈으로 읽는다 (`senses.Senses`): 실물 당기기 걸음(`real_judge.pull_part`)과 같은 짜임의 칸이 된다. 옆에서 본
    시도는 그대로 읽는다 (그 걸음은 트윈에만 있다).

    ends면 위층이 간 양을 끝면이 보이는 층만으로 읽는다 (`senses.Ends`): 트윈의 시도는 블록 자세에서, 실물 시도는 `reads_ends`에서.
    blind는 트윈의 읽기 가운데 휨이 안 읽히는 것으로 뽑는 몫이다 (실물 시도는 읽힌 그대로다)."""
    rows, meta, cols = read_parts(folders)
    # 놓은 블록을 다시 문 것(`bites=2`)은 밀던 걸음이 앞 시도의 것이다: 같은 걸음을 두 번 배우지 않는다
    keep = [
        i
        for i in range(len(rows))
        if len(rows[i]) > 1 and meta[i]["result"] != "broken" and meta[i].get("bite", 1) == 1
    ]
    known = pulled_ends(pulled) if pulled else {}
    keys = keys_of(folders) if pulled else [""] * len(rows)
    for i in list(keep):
        # 실물 판 프로그램의 당기기(`extract.Program`)로 둔 시도는 당긴 손짓의 뜻이 손짓 표와 달라 늘 물기에서 자른다
        if pulled or meta[i].get("program"):
            cut = handed_over(rows[i], meta[i], cols, known, keys[i])
            if cut is None:
                keep.remove(i)
            else:
                rows[i], meta[i] = cut
    if eyes == "real":
        meta = [{**m, "read_eyes": "real"} if m.get("straight") else m for m in meta]
    work: list[tuple[Any, ...]] = [(rows[i], meta[i], cols, draws, i, reward) for i in keep]
    if ends or blind > 0.0:
        seen: list[F] | list[None] = read_seen(folders) if ends else [None] * len(rows)
        work = [
            (*job, None if (s := seen[i]) is None else s[: len(rows[i])], blind)
            for job, i in zip(work, keep, strict=True)
        ]
    with ProcessPoolExecutor(jobs) as pool:
        got = list(pool.map(one, work, chunksize=64))
    kept = [meta[i] for i in keep]
    if real:
        items, more = real_items(real, times, reward, ends, bool(pulled))
        got += items
        kept += more
    sizes = [len(g["a"]) for g in got]
    out: dict[str, Any] = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
    out["group"] = np.repeat(np.arange(len(got)), sizes)
    out["meta"] = kept
    return out


def bits(mask: NDArray[np.int64]) -> NDArray[np.bool_]:
    return ((mask[:, None] >> np.arange(ACTIONS)[None, :]) & 1).astype(np.bool_)


STEP_PARTS = ("x", "nx", "a", "r", "g", "done", "known", "test_idx")
_HELD: dict[str, Any] = {}


def put_steps(folder: Path, data: dict[str, Any], picks: list[NDArray[np.int64]]) -> None:
    """배울 걸음들과 망마다 뽑은 걸음 번호를 폴더에 적는다: 망을 가르치는 프로세스들이 여기서 읽는다.

    x와 nx는 이미 편 칸(평균을 빼고 흩어짐으로 나눠 자른 것)이다."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in STEP_PARTS:
        np.save(folder / f"{name}.npy", data[name])
    for k, idx in enumerate(picks):
        np.save(folder / f"pick{k}.npy", idx)


def held_steps(folder: str, dev: Any) -> dict[str, Any]:
    """폴더의 걸음들을 이 프로세스에 한 번만 올린다."""
    import torch

    key = (folder, str(dev))
    if _HELD.get("key") != key:
        kinds = {"a": torch.int64, "known": torch.bool, "test_idx": torch.int64}
        _HELD.clear()
        _HELD["key"] = key
        for name in STEP_PARTS:
            _HELD[name] = torch.as_tensor(
                np.load(Path(folder) / f"{name}.npy"),
                dtype=kinds.get(name, torch.float32),
                device=dev,
            )
    return _HELD


def body(width: int, outs: int, dev: Any, size: int = sn.SIZE) -> Any:
    from torch import nn

    return nn.Sequential(
        nn.Linear(size, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, outs),
    ).to(dev)


def misfit(how: str = "square") -> Any:
    """값과 실제 점수의 차를 재는 법. square는 차의 제곱이라 배운 값이 평균이 된다. huber(12-27까지의 모든 값 망)는 1보다 큰 차를 곧은 줄로 깎아
    재서 드문 무너짐(-5)을 거의 안 봤다: 여덟에 하나 무너지는 손짓의 값이 평균 +0.28인데 +0.85로 나왔다 (`test_extract_fit.py`)."""
    from torch import nn

    if how == "huber":
        return nn.SmoothL1Loss()
    square = nn.MSELoss()
    return lambda value, score: 0.5 * square(value, score)


def quick() -> None:
    """이 프로세스의 셈에서 비정규 수(float32로 1.2e-38보다 작은 수)를 0으로 내린다.

    기록 전체로 가르치면 걸음이 쌓일수록 그런 수의 셈이 늘어 걸음 하나가 7 ms에서 15 ms 넘게 느려졌다 (12-25에 잼, 묶음 512: 0으로
    내리면 6 ms 안팎으로 고르다). 값에는 1e-38 아래의 차만 생긴다."""
    import torch

    torch.set_flush_denormal(True)


def layers_of(q: Any) -> list[tuple[F, F]]:
    from torch import nn

    return [
        (
            m.weight.detach().cpu().numpy().astype(np.float64),
            m.bias.detach().cpu().numpy().astype(np.float64),
        )
        for m in q
        if isinstance(m, nn.Linear)
    ]


def learn_one(job: dict[str, Any]) -> dict[str, Any]:
    """망 하나를 가르친다: 끝 점수에 맞추고(mc), iql이면 이어서 다음 걸음의 값으로 맞춘다.

    망끼리는 서로를 보지 않는다 (iql의 과녁은 제 V다). 그래서 프로세스마다 하나씩 나눠 돌릴 수 있고(`learn`), 한 줄로 돌린 것과
    결과가 같다: 망마다 제 난수(seed * 100 + k)로 처음 값과 걸음 차례를 뽑는다."""
    import copy

    import torch

    o, k, began = job["o"], job["k"], job["began"]
    low, high = job["low"], job["high"]
    torch.set_num_threads(o.threads)
    quick()
    dev = torch.device("cuda" if o.cuda and torch.cuda.is_available() else "cpu")
    d = held_steps(job["folder"], dev)
    x, nx, a, r, g = d["x"], d["nx"], d["a"], d["r"], d["g"]
    done, known, test_idx = d["done"], d["known"], d["test_idx"]
    idx = torch.as_tensor(
        np.load(Path(job["folder"]) / f"pick{k}.npy"), dtype=torch.int64, device=dev
    )
    miss = misfit(getattr(o, "loss", "square"))
    log: list[dict[str, Any]] = []
    torch.manual_seed(o.seed * 100 + k)
    q = body(o.width, job["acts"], dev, x.shape[1])
    # 끝 점수에 맞추는 이 단계는 끝을 아는 걸음만 쓴다 (물기에서 자른 실물 걸음은 뒤 단계에서 다음 걸음의 값을 이어 받는다)
    ended = idx[known[idx]]
    opt = torch.optim.Adam(q.parameters(), lr=o.lr, weight_decay=o.decay)
    best: tuple[float, int, Any] = (np.inf, 0, None)
    for epoch in range(o.epochs):
        perm = ended[torch.randperm(len(ended), device=dev)]
        total = 0.0
        for i in range(0, len(perm), o.batch):
            b = perm[i : i + o.batch]
            loss = miss(q(x[b]).gather(1, a[b, None])[:, 0], g[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        with torch.no_grad():
            held = float(miss(q(x[test_idx]).gather(1, a[test_idx, None])[:, 0], g[test_idx]))
        log.append({"net": k, "epoch": epoch + 1, "train": total / len(perm), "held_mc": held})
        # 떼어 둔 탑의 실제 점수에 가장 잘 맞은 때의 망을 쓴다 (외우기 전)
        if held < best[0]:
            best = (held, epoch + 1, {n: v.clone() for n, v in q.state_dict().items()})
        if epoch + 1 - best[1] >= o.patience:
            break
    if best[2] is not None:
        q.load_state_dict(best[2])
    print(
        f"망 {k + 1}/{o.nets}: 배운 걸음 {len(idx)}, 쓴 때 {best[1]}번째,"
        f" 떼어 둔 탑의 실제 점수와의 차 {best[0]:.4f} (손짓 평균만 내면 {job['floor']:.4f}),"
        f" {time.time() - began:.0f}초",
        flush=True,
    )

    rounds: list[tuple[float, float]] = []
    if o.how == "iql":

        def lean(u: Any) -> Any:
            # 위쪽 기댓값: 값이 Q보다 낮을 때(u > 0)를 tau, 높을 때를 1 - tau로 센다
            return (torch.where(u > 0, o.tau, 1.0 - o.tau) * u * u).mean()

        v = body(o.width, 1, dev, x.shape[1])
        qs = copy.deepcopy(q)  # 천천히 따라가는 Q: V의 과녁
        ov = torch.optim.Adam(v.parameters(), lr=o.lr, weight_decay=o.decay)
        oq = torch.optim.Adam(q.parameters(), lr=o.lr * 0.3, weight_decay=o.decay)
        for rnd in range(-3, o.rounds):
            total = 0.0
            perm = idx[torch.randperm(len(idx), device=dev)]
            for i in range(0, len(perm), o.batch):
                b = perm[i : i + o.batch]
                with torch.no_grad():
                    had = qs(x[b]).gather(1, a[b, None])[:, 0]
                loss_v = lean(had - v(x[b])[:, 0])
                ov.zero_grad()
                loss_v.backward()
                ov.step()
                if rnd < 0:
                    continue  # 처음 몇 바퀴는 V만 지금 Q에 맞춘다
                with torch.no_grad():
                    # 값은 기록에서 본 점수의 범위를 벗어날 수 없다
                    goal = r[b] + (1.0 - done[b]) * v(nx[b])[:, 0].clamp(low, high)
                loss = miss(q(x[b]).gather(1, a[b, None])[:, 0], goal)
                oq.zero_grad()
                loss.backward()
                oq.step()
                total += float(loss.detach()) * len(b) / len(perm)
                with torch.no_grad():
                    for ps, pq in zip(qs.parameters(), q.parameters(), strict=True):
                        ps.lerp_(pq, 0.02)
            if rnd >= 0:
                with torch.no_grad():
                    worth = float(v(x[test_idx])[:, 0].mean())
                rounds.append((total, worth))
                if rnd % 10 == 9 or rnd == o.rounds - 1:
                    print(
                        f"망 {k + 1}/{o.nets} 되풀이 {rnd + 1}/{o.rounds}: 맞춤 {total:.4f},"
                        f" 떼어 둔 탑의 걸음 값 평균 {worth:+.3f}, {time.time() - began:.0f}초",
                        flush=True,
                    )
    return {"k": k, "log": log, "rounds": rounds, "layers": layers_of(q)}


def learn(
    o: argparse.Namespace,
    folder: Path,
    low: float,
    high: float,
    began: float,
    floor: float = 0.0,
    acts: int = ACTIONS,
) -> list[dict[str, Any]]:
    """망들을 가르친다 (`put_steps`가 적은 폴더에서). acts는 손짓의 수다. `o.procs`가 1보다 크면 프로세스마다 하나씩 나눠 돌린다."""
    jobs = [
        {
            "o": o,
            "k": k,
            "folder": str(folder),
            "low": low,
            "high": high,
            "began": began,
            "floor": floor,
            "acts": acts,
        }
        for k in range(o.nets)
    ]
    if o.procs <= 1:
        got = [learn_one(j) for j in jobs]
        _HELD.clear()
        return got
    with ProcessPoolExecutor(min(o.procs, o.nets)) as pool:
        return list(pool.map(learn_one, jobs))


def fqi(
    o: argparse.Namespace,
    folder: Path,
    layers: list[list[tuple[F, F]]],
    picks: list[NDArray[np.int64]],
    nmask: NDArray[np.bool_],
    low: float,
    high: float,
    began: float,
) -> tuple[list[list[tuple[F, F]]], list[dict[str, Any]]]:
    """적합 Q 반복: 과녁 = 점수 + 다음 걸음에서 고를 수 있는 손짓의 가장 큰 값. 그 값은 망들의 평균에서 흩어짐을 뺀 것이다
    (기록에 드문 손짓은 망마다 값이 달라 깎인다). 망들이 서로를 보므로 한 프로세스에서 한 바퀴씩 같이 돌린다."""
    import torch
    from torch import nn

    torch.set_num_threads(o.threads)
    quick()
    dev = torch.device("cuda" if o.cuda and torch.cuda.is_available() else "cpu")
    d = held_steps(str(folder), dev)
    x, nx, a, r = d["x"], d["nx"], d["a"], d["r"]
    done, test_idx = d["done"], d["test_idx"]
    mask = torch.as_tensor(nmask, dtype=torch.bool, device=dev)
    miss = misfit(getattr(o, "loss", "square"))
    nets = []
    for given in layers:
        q = body(o.width, ACTIONS, dev)
        for m, (w, b) in zip([m for m in q if isinstance(m, nn.Linear)], given, strict=True):
            m.weight.data = torch.as_tensor(w, dtype=torch.float32, device=dev)
            m.bias.data = torch.as_tensor(b, dtype=torch.float32, device=dev)
        nets.append(q)
    picks_of = [torch.as_tensor(p, dtype=torch.int64, device=dev) for p in picks]
    log: list[dict[str, Any]] = []
    opts = [torch.optim.Adam(q.parameters(), lr=o.lr * 0.3, weight_decay=o.decay) for q in nets]
    for rnd in range(o.rounds):
        with torch.no_grad():
            nq = torch.stack([q(nx) for q in nets])
            sure = nq.mean(dim=0) - o.doubt * nq.std(dim=0)
            best_next = sure.masked_fill(~mask, -1e9).max(dim=1).values.clamp(low, high)
            target = r + (1.0 - done) * best_next
        total = 0.0
        for q, opt, idx in zip(nets, opts, picks_of, strict=True):
            perm = idx[torch.randperm(len(idx), device=dev)]
            for i in range(0, len(perm), o.batch):
                b = perm[i : i + o.batch]
                loss = miss(q(x[b]).gather(1, a[b, None])[:, 0], target[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(b) / len(perm) / len(nets)
        with torch.no_grad():
            seen = torch.stack([q(x[test_idx]) for q in nets]).mean(dim=0)
            td = float(miss(seen.gather(1, a[test_idx, None])[:, 0], target[test_idx]))
        log.append(
            {"round": rnd + 1, "train": total, "held_td": td, "target": float(target.mean())}
        )
        if rnd % 5 == 4 or rnd == o.rounds - 1:
            print(
                f"되풀이 {rnd + 1}/{o.rounds}: 맞춤 {total:.4f}, 떼어 둔 탑의 과녁과의 차 {td:.4f},"
                f" 과녁 평균 {float(target.mean()):+.3f}, {time.time() - began:.0f}초",
                flush=True,
            )
    _HELD.clear()
    return [layers_of(q) for q in nets], log


def fit(o: argparse.Namespace) -> None:
    import torch

    began = time.time()
    # 떨어뜨린 끝의 점수만 바꿔 배울 수 있다: 더 빼기와 덜 떨어뜨리기 사이에서 어디에 설지를 정하는 손잡이다.
    # 견줄 때의 점수(extract.py show)는 늘 같은 잣대(-5)다
    reward = sn.Reward(fell=o.fell)
    parts, digest = digest_of(o.data)
    if o.real:
        import hashlib

        digest = hashlib.sha256(digest.encode() + Path(o.real).read_bytes()).hexdigest()
    if o.pulled:
        import hashlib

        again = json.dumps(pulled_ends(o.pulled), sort_keys=True)
        digest = hashlib.sha256((digest + again).encode()).hexdigest()
    d = dataset(
        o.data,
        o.draws,
        o.jobs,
        reward,
        o.real,
        o.real_times,
        o.eyes,
        o.ends,
        o.blind,
        o.pulled,
    )
    meta = d["meta"]
    n_try = len(meta)
    ends: dict[str, int] = {}
    for m in meta:
        ends[m["result"]] = ends.get(m["result"], 0) + 1
    score = np.array([reward.end(m["result"], m["over_mm"]) for m in meta])
    print(
        f"시도 {n_try}, 걸음 {len(d['a']) // o.draws} × 읽기 {o.draws} = {len(d['a'])},"
        f" 칸 만들기 {time.time() - began:.0f}초"
    )
    print(
        "기록을 모은 쪽의 끝: "
        + ", ".join(f"{k} {v / n_try:.0%}" for k, v in sorted(ends.items(), key=lambda kv: -kv[1]))
        + f" | 시도마다 끝 점수 평균 {score.mean():+.3f}"
    )
    assert (bits(d["mask"])[np.arange(len(d["a"])), d["a"]]).all(), (
        "고를 수 없는 손짓이 기록에 있다"
    )

    rng = np.random.default_rng(o.seed)
    # 같은 탑의 시도는 서로 닮았다: 떼어 두는 것은 탑(씨앗)째로 한다
    towers = sorted({m["seed"] for m in meta})
    # 실물 시도(씨앗이 음수)는 떼어 두지 않는다: 몇 개뿐이라 모두 배우는 쪽에 둔다
    apart = {
        s for s, u in zip(towers, rng.random(len(towers)), strict=True) if u < o.hold and s >= 0
    }
    hold = np.array([m["seed"] in apart for m in meta])
    test = hold[d["group"]]
    mean = d["x"][~test].mean(axis=0)
    scale = np.maximum(d["x"][~test].std(axis=0), 1e-3)
    low, high = float(d["g"].min()), float(d["g"].max())
    group = d["group"]
    train_idx = np.flatnonzero(~test)
    test_rows = np.flatnonzero(test)
    # 견줄 바닥: 손짓마다 배운 쪽의 평균 점수만 내는 것 (칸을 안 본다)
    a, g = torch.as_tensor(d["a"], dtype=torch.int64), torch.as_tensor(d["g"], dtype=torch.float32)
    ends_known = torch.as_tensor(train_idx[d["known"][train_idx]], dtype=torch.int64)
    flat = torch.stack(
        [
            g[ends_known][a[ends_known] == k].mean()
            if bool((a[ends_known] == k).any())
            else g.mean()
            for k in range(ACTIONS)
        ]
    )
    floor = float(misfit(o.loss)(flat[a[test_rows]], g[test_rows]))
    # 망마다 시도를 다시 뽑아(있는 것에서 되풀이를 허락하고) 서로 다르게 배우게 한다
    drawn: list[NDArray[np.int64]] = []
    for _ in range(o.nets):
        weight = (
            rng.poisson(1.0, n_try)[group[train_idx]] if o.nets > 1 else np.ones(len(train_idx))
        )
        drawn.append(np.repeat(train_idx, weight.astype(np.int64)))
    # 평균에서 수십 배 벗어난 칸(튄 읽기)은 자른다: 다음 걸음의 값을 과녁에 쓰는 방식에서는 그런 칸이 값을 터뜨린다
    steps_at = Path(o.out) / "fit-steps"
    put_steps(
        steps_at,
        {
            "x": np.clip((d["x"] - mean) / scale, -sn.CLIP, sn.CLIP).astype(np.float32),
            "nx": np.clip((d["nx"] - mean) / scale, -sn.CLIP, sn.CLIP).astype(np.float32),
            "a": d["a"],
            "r": d["r"],
            "g": d["g"],
            "done": d["done"],
            "known": d["known"],
            "test_idx": test_rows,
        },
        drawn,
    )
    try:
        taught = learn(o, steps_at, low, high, began, floor)
        layers = [n["layers"] for n in taught]
        log: list[dict[str, Any]] = [row for n in taught for row in n["log"]]
        if o.how == "iql":
            for rnd in range(o.rounds):
                total = float(np.mean([n["rounds"][rnd][0] for n in taught]))
                worth = float(np.mean([n["rounds"][rnd][1] for n in taught]))
                log.append({"round": rnd + 1, "train": total, "held_value": worth})
                if rnd % 10 == 9 or rnd == o.rounds - 1:
                    print(
                        f"되풀이 {rnd + 1}/{o.rounds}: 맞춤 {total:.4f},"
                        f" 떼어 둔 탑의 걸음 값 평균 {worth:+.3f}"
                    )
            print(
                f"망 {o.nets}개를 프로세스 {max(1, min(o.procs, o.nets))}개로 가르침, {time.time() - began:.0f}초"
            )
        if o.how == "fqi":
            layers, more = fqi(o, steps_at, layers, drawn, bits(d["nmask"]), low, high, began)
            log += more
    finally:
        shutil.rmtree(steps_at, ignore_errors=True)

    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    save: dict[str, Any] = {
        "nets": o.nets,
        "layers": 3,
        "mean": mean,
        "scale": scale,
        "clip": sn.CLIP,
        "ends": bool(o.ends),
        "blind": float(o.blind),
    }
    for k, given in enumerate(layers):
        for i, (w, b) in enumerate(given):
            save[f"w{k}_{i}"] = w
            save[f"b{k}_{i}"] = b
    np.savez(out / "q.npz", **save)

    # 떼어 둔 시도의 첫 걸음에서: 망이 내다본 값과 고른 손짓, 기록에서 실제로 고른 손짓
    policy = sn.QPolicy(out / "q.npz")
    first = np.flatnonzero(test & (np.r_[True, np.diff(group) != 0]))
    picks = np.zeros(ACTIONS, dtype=np.int64)
    seen_first: list[float] = []
    for i in first:
        v = policy.values(d["x"][i]).mean(axis=0)
        v[~bits(d["mask"][i : i + 1])[0]] = -np.inf
        picks[int(np.argmax(v))] += 1
        seen_first.append(float(v.max()))
    same = []
    for i in np.flatnonzero(test)[:: max(1, int(test.sum()) // 4000)]:
        v = policy.values(d["x"][i]).mean(axis=0)
        v[~bits(d["mask"][i : i + 1])[0]] = -np.inf
        same.append(int(np.argmax(v)) == int(d["a"][i]))
    note = {
        "how": o.how,
        "args": {k: v for k, v in vars(o).items() if k != "cmd"},
        "started": began,
        "ended": time.time(),
        "parts": parts,
        "digest": digest,
        "towers": len(towers),
        "turned_tries": sum(1 for m in meta if m.get("quarters", 0) > 0),
        "vla_tries": sum(1 for m in meta if m.get("who") == "vla"),
        "real_tries": sum(1 for m in meta if m.get("real")),
        "real_learned_tries": sum(1 for m in meta if m.get("who") == "real-q"),
        "straight_tries": sum(1 for m in meta if m.get("straight")),
        "real_eyes_tries": sum(1 for m in meta if m.get("read_eyes") == "real"),
        "end_eyes": bool(o.ends),
        "blind_share": float(o.blind),
        "pulled_again": len(pulled_ends(o.pulled)) if o.pulled else 0,
        "data": o.data,
        "tries": n_try,
        "steps": len(d["a"]) // o.draws,
        "draws": o.draws,
        "ends": ends,
        "behaviour_score": float(score.mean()),
        "held_floor": floor,
        "held_first_value": float(np.mean(seen_first)) if seen_first else None,
        "agree": float(np.mean(same)) if same else None,
        "log": log,
        "seconds": round(time.time() - began),
    }
    (out / "fit.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"떼어 둔 시도 {len(first)}의 첫 걸음: 망이 내다본 값 평균 {note['held_first_value']:+.3f}"
        f" (기록을 모은 쪽은 {score[hold].mean():+.3f}),"
        f" 기록과 같은 손짓을 고른 몫 {note['agree']:.0%} → {out / 'q.npz'}"
    )
    track.after_training("value", out, o.name)


def real(o: argparse.Namespace) -> None:
    """12-23 실물 밀기 여섯의 걸음 기록을 배운 망에 넣어, 걸음마다 무엇을 고르는지 본다. 실물은 그때 규칙(갈래 007)이 골랐다."""
    policy = sn.QPolicy(o.policy)
    book = json.loads(Path(o.drive).read_text(encoding="utf-8"))["pushes"]
    r = sn.READ.index
    found = []
    for p in book:
        steps = p["steps"]
        reads = np.zeros((len(steps), len(sn.READ)))
        for i, s in enumerate(steps):
            if policy.ends:
                # 끝면 층만 읽는 눈으로 배운 값 망: 걸음 기록의 블록마다 읽은 값에서 같은 셈으로 낸다
                s = {**s, "above_mm": sn.seen_above(s.get("faces"), p["layer"])}
            for key, col in (
                ("sent_mm", "sent"),
                ("at_mm", "at"),
                ("flex_mm", "flex"),
                ("block_mm", "block"),
                ("above_mm", "above"),
                ("beside_mm", "beside"),
                ("below_mm", "below"),
            ):
                reads[i, r(col)] = np.nan if s[key] is None else s[key]
        line = []
        stop = None
        for i in range(len(steps)):
            x = sn.features(reads[: i + 1], p["layer"], 0)
            v = policy.values(x).mean(axis=0)
            block = reads[i, r("block")]
            mask = np.zeros(ACTIONS, dtype=np.bool_)
            mask[[PUSH1, PUSH4, LEAVE]] = True
            mask[GRIP] = bool(block >= 16.0)
            v[~mask] = -np.inf
            pick = int(np.argmax(v))
            line.append(NAMES[pick])
            if stop is None and pick in (GRIP, LEAVE):
                stop = (
                    i,
                    pick,
                    float(steps[i]["sent_mm"]),
                    float(v[pick]),
                    float(max(v[PUSH1], v[PUSH4])),
                )
        last = steps[-1]
        did = (
            "끝까지 고르지 않음(계속 밀기)"
            if stop is None
            else f"{stop[2]:.1f} mm에서 {NAMES[stop[1]]} (값 {stop[3]:+.2f}, 밀기의 값 {stop[4]:+.2f})"
        )
        print(
            f"{p['name']} ({p['layer']}층, 실물은 {last['sent_mm']:.1f} mm에서 {p['verdict']}): {did}\n"
            f"    걸음마다: {' '.join(line)}"
        )
        # 맞음: 끝까지 밀린 밀기는 그만을 고르지 않고(물기는 밀기를 마친 것이다), 끌려간 밀기는 실물이 멈춘 깊이까지 안에 그만을 고른다
        left = stop is not None and stop[1] == LEAVE
        right = (not left) if p["verdict"] == "out" else left
        found.append(
            {
                "push": p["name"],
                "layer": p["layer"],
                "real": p["verdict"],
                "real_stop_mm": float(last["sent_mm"]),
                "stop_mm": None if stop is None else stop[2],
                "stop": None if stop is None else NAMES[stop[1]],
                "right": bool(right),
                "picks": line,
            }
        )
    same = sum(f["right"] for f in found)
    print(f"실물과 같은 쪽을 고른 밀기 {same}/{len(found)}")
    Path(o.policy).with_name("real.json").write_text(
        json.dumps({"right": same, "pushes": found}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if (Path(o.policy).parent / track.MARK).exists():
        track.main(["real", str(Path(o.policy).parent)])


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("data", nargs="+")
    f.add_argument("--out", required=True)
    f.add_argument("--name", default="", help="MLflow 실행 이름 (없으면 out 폴더 이름)")
    f.add_argument("--how", default="mc", choices=["mc", "fqi", "iql"])
    f.add_argument("--tau", type=float, default=0.8, help="iql에서 값의 위쪽 기댓값")
    f.add_argument(
        "--loss",
        default="square",
        choices=["square", "huber"],
        help="값과 점수의 차를 재는 법. huber는 12-27까지의 것 (견줄 때만 쓴다, `misfit`)",
    )
    f.add_argument("--draws", type=int, default=4)
    f.add_argument("--nets", type=int, default=5)
    f.add_argument("--width", type=int, default=128)
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--patience", type=int, default=6, help="mc에서 나아지지 않아도 더 도는 횟수")
    f.add_argument("--hold", type=float, default=0.15, help="떼어 두는 탑의 몫")
    f.add_argument("--decay", type=float, default=1e-4)
    f.add_argument("--doubt", type=float, default=0.5, help="fqi 과녁에서 망들의 흩어짐을 빼는 몫")
    f.add_argument("--rounds", type=int, default=30, help="fqi와 iql에서 mc 뒤에 더 도는 횟수")
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--jobs", type=int, default=8)
    f.add_argument(
        "--threads", type=int, default=4, help="학습에 쓰는 CPU 스레드 수 (프로세스마다)"
    )
    f.add_argument(
        "--procs", type=int, default=1, help="망을 이만큼의 프로세스로 나눠 가르친다 (결과는 같다)"
    )
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--cuda", action="store_true")
    f.add_argument(
        "--fell", type=float, default=sn.Reward().fell, help="다른 블록을 떨어뜨린 끝의 점수"
    )
    f.add_argument("--real", default="", help="실물 밀기 기록 (real_judge.py tries가 쓴 파일)")
    f.add_argument(
        "--eyes",
        default="twin",
        choices=["twin", "real"],
        help="real이면 바로 문 시도(straight)의 당기기 단계를 실물 판 프로그램의 눈으로 읽는다",
    )
    f.add_argument(
        "--real-times", type=int, default=40, help="실물 시도 하나를 이만큼 되풀이해 넣는다 (무게)"
    )
    f.add_argument(
        "--ends",
        action="store_true",
        help="위층이 간 양을 끝면이 보이는 층만으로 읽은 값으로 배운다 (senses.Ends): 쓰는 쪽도 같은 읽기를 넣는다",
    )
    f.add_argument(
        "--blind",
        type=float,
        default=0.0,
        help="트윈의 읽기 가운데 휨이 끝까지 안 읽히는 것으로 뽑는 몫 (12-23과 12-27 실물 판을 합쳐 밀기와 톡 21번 가운데 7번)",
    )
    f.add_argument(
        "--pulled",
        nargs="*",
        default=[],
        help="물기부터는 실물 판 프로그램이 당긴다고 두고 배운다: `pull_ways.py again`이 끝을 적은 폴더",
    )
    r = sub.add_parser("real")
    r.add_argument("policy")
    r.add_argument("drive")
    o = a.parse_args()
    {"fit": fit, "real": real}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
