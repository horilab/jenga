"""다음 실물 판에서 얻을 것을, 지금 가진 기록에서 세고 셈해 뽑는다 (갈래 008).

사용자 (12-24): "스스로 배우고 학습하다가 아 이건 진짜 실물데이터가 필요한데 싶으면 그것만 나한테 실물테스트 실물데이터좀 모아보자 이러고
실물데이터 모이면 다시 돌면서 점점 좋아지는 구조야?"

손으로 적는 목록이 아니다. 넷을 파일에서 잰다.

1. 없는 종류: 값 망이 고르는 일(밀기, 옆에서 보기, 당기기, 놓기)과 시도의 끝마다 실물 기록이 몇 개인가. 0인 것이 먼저다.
2. 안 가 본 층: 트윈의 견줄 판에서 정책이 손을 댄 층 가운데 실물 기록이 없는 층과, 정책이 그 층에 손대는 몫.
3. 트윈 밖의 실물: 실물 걸음의 칸에서 가장 가까운 트윈 걸음까지의 거리를, 트윈 걸음이 다른 시도의 트윈 걸음까지 가는 거리와 견준다.
   그 거리의 95 % 자리보다 먼 실물 걸음은 트윈이 못 내는 실물이다: 어느 칸이 다른지도 같이 낸다. 트윈 걸음은 그 값 망이 둔 판의 것과
   배운 기록(`--taught`)의 것이다: 값 망이 일찍 그만두는 밀기는 스스로 둔 판에 남지 않는다.
4. 값 망이 갈리는 곳: 실물 걸음에서 망들이 내는 값의 흩어짐을 트윈 걸음에서의 흩어짐과 견준다.

    python wants.py <값 망 fit 폴더> <실물 기록 json> <트윈 견줄 판 폴더> --out <real-wants.json>

실물 기록은 `cycle.py`가 쓴 파일이다: 밀기 걸음은 판의 걸음 기록에서(`real_judge.tries_of`), 당기기 걸음과 놓기는 판의 글 기록에서
되읽은 것이다(`real_notes.py`). 목록은 셋으로 가른다: 지금 프로그램으로 실물 판을 하면 얻는 것(`from: run`), 실물 판 프로그램에 그
걸음이 없는 것(`from: code`: 옆에서 보기는 트윈에만 있다), 트윈에 그 일이 없어 실물 기록이 있어도 배우는 데 못 쓰는 것(`from: twin`).

"청한 뒤 실물에서 들어온 것"은 목록을 낸 뒤에 장부에 새로 오른 판이 가져온 것만 센다: 세는 법을 고쳐서 늘어난 수는 들어온 것이 아니다.
"""

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import extract_fit as ef
import numpy as np
import senses as sn
from numpy.typing import NDArray

F = NDArray[np.float64]
PUSH = slice(1, 23)
"""밀기 단계에서 뜻이 있는 칸 (`senses.features`의 1 ~ 22째)"""
NAMES = (
    "보낸 깊이",
    "걸음 수",
    "휨 (지금)",
    "휨 (앞 걸음)",
    "휨 (네 걸음 평균)",
    "휨 (가장 큰 것)",
    "휨 (닿은 뒤 평균)",
    "닿았나",
    "블록이 간 양 (셈)",
    "블록이 간 양 (본 것)",
    "위층이 간 양 (지금)",
    "위층이 간 양 (세 걸음)",
    "위층이 간 양 (처음 세 걸음)",
    "위층의 기울기",
    "옆 블록이 간 양 (지금)",
    "옆 블록이 달라진 양",
    "옆 블록의 기울기",
    "아래층이 간 양",
    "아래층의 기울기",
    "끝 높이가 달라진 양",
    "층",
    "가운데 자리인가",
)
PUSH_ACTIONS = 4
"""밀기 단계의 손짓 (1 mm, 4 mm, 물기, 그만)"""
PULL = slice(sn.SIZE - 15, sn.SIZE)
"""당기기 단계의 칸 (`senses.features`의 끝 열다섯)"""
PULL_NAMES = (
    "당긴 양",
    "당긴 걸음 수",
    "블록이 나온 양",
    "물기 앞에 블록이 나와 있던 양",
    "위층이 따라온 양 (세 걸음)",
    "위층이 따라온 양 (지금)",
    "위층의 기울기",
    "옆 블록이 따라온 양",
    "옆 블록의 기울기",
    "아래층이 따라온 양",
    "물 때 끝 높이가 달라진 양",
    "당기며 끝 높이가 달라진 양",
    "끝 높이의 기울기",
    "문 폭",
    "손을 낮춘 양",
)
FAR = 95.0
"""트윈 걸음끼리의 거리에서 이 자리(%)보다 멀면 트윈 밖으로 센다"""
PHASELESS = ("옆에서 본 걸음",)
"""실물 판 프로그램에 없는 걸음: 트윈에서는 물기 전에 판을 돌려 옆에서 보지만 실물 프로그램은 그러지 않는다"""
Rows = Sequence[dict[str, Any]]


def kinds(tries: Rows, pulls: Rows = (), places: Rows = ()) -> dict[str, int]:
    """실물 기록의 종류마다 수. pulls와 places는 판의 글 기록에서 되읽은 당기기들과 놓기들이다 (`real_notes.read_notes`)."""
    ended = [t for t in tries if len(t["actions"]) == len(t["reads"])]
    taps = sum(bool(t.get("tap")) for t in tries)
    return {
        # 12-25부터 시도에는 당기기 단계의 손짓도 있다 (`real_judge.tries_of`): 밀기 걸음은 밀기 단계의 손짓만 센다
        "밀기 걸음": sum(sum(a < PUSH_ACTIONS for a in t["actions"]) for t in tries),
        # 톡 쳐 본 것은 두 걸음 뒤에 그만두는 것이 정해져 있다: 그만둘 때를 고른 밀기가 아니다
        "그만둔 끝을 아는 밀기": sum(t["result"] == "left" and not t.get("tap") for t in ended),
        **({"톡 쳐 본 블록": taps} if taps else {}),
        "물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도": sum(
            t["result"] in ("out", "fell", "let-go") for t in ended
        ),
        "배운 정책이 둔 시도": sum(t["who"] == "real-q" for t in tries),
        "당기기 걸음": sum(len(p["steps"]) for p in pulls),
        "탑 위에 놓기": len(places),
        **dict.fromkeys(PHASELESS, 0),
    }


def twin_kinds(*datasets: Mapping[str, Any]) -> dict[str, int]:
    """트윈에 그 일이 몇 번 있었는가 (값 망이 둔 판과 배운 기록을 합쳐): 0이면 배우는 환경에 그 일이 없다."""
    actions = np.concatenate([d["a"] for d in datasets])
    results = [str(m.get("result", "")) for d in datasets for m in d["meta"]]
    return {
        "밀기 걸음": int((actions < PUSH_ACTIONS).sum()),
        "당기기 걸음": int((actions >= PUSH_ACTIONS).sum()),
        "탑 위에 놓기": sum(r == "placed" for r in results),
    }


def nearest(
    a: F, b: F, a_group: NDArray[Any] | None = None, b_group: NDArray[Any] | None = None
) -> F:
    """a의 줄마다 b에서 가장 가까운 줄까지의 거리와 그 줄의 번호 (묶음을 주면 같은 묶음의 줄은 뺀다)."""
    out = np.zeros((len(a), 2))
    size = (b**2).sum(axis=1)
    for i in range(0, len(a), 256):
        part = a[i : i + 256]
        # 줄이 십만이 넘어도 되게, 줄마다 빼지 않고 길이와 곱으로 셈한다
        d = np.sqrt(
            np.maximum((part**2).sum(axis=1)[:, None] + size[None, :] - 2.0 * part @ b.T, 0.0)
        )
        if a_group is not None and b_group is not None:
            d[a_group[i : i + 256, None] == b_group[None, :]] = np.inf
        at = d.argmin(axis=1)
        out[i : i + 256, 0], out[i : i + 256, 1] = d[np.arange(len(at)), at], at
    return out


def outside(
    real: F, twin: F, group: NDArray[Any], rng: np.random.Generator, most: int = 2000
) -> dict[str, Any]:
    """실물 걸음 가운데 트윈 밖에 있는 몫과, 그 걸음들에서 가장 다른 칸들.

    칸마다 트윈 걸음의 흩어짐으로 나눈 뒤 잰다. 문턱은 트윈 걸음이 다른 시도의 트윈 걸음까지 가는 거리의 FAR % 자리다."""
    mean, scale = twin.mean(axis=0), np.maximum(twin.std(axis=0), 1e-3)
    t, r = (twin - mean) / scale, (real - mean) / scale
    pick = rng.choice(len(t), size=min(most, len(t)), replace=False)
    among = nearest(t[pick], t, group[pick], group)[:, 0]
    limit = float(np.percentile(among, FAR))
    found = nearest(r, t)
    far = found[:, 0] > limit
    gap = (r - t[found[:, 1].astype(np.int64)]) ** 2
    part = gap[far].mean(axis=0) if far.any() else np.zeros(real.shape[1])
    order = np.argsort(-part)[:3]
    return {
        "share": float(far.mean()),
        "far": far,
        "limit": limit,
        "real_median": float(np.median(found[:, 0])),
        "twin_median": float(np.median(among)),
        "unlike": [(int(k), float(part[k] / max(part.sum(), 1e-9))) for k in order],
    }


def push_steps(*played: dict[str, Any]) -> tuple[F, NDArray[np.int64]]:
    """트윈 기록들(`extract_fit.dataset`)의 밀기 걸음을 밀기 칸만으로 모은 것과, 걸음마다 어느 시도인가 (기록끼리 번호가 겹치지 않게)."""
    rows, groups, at = [], [], 0
    for d in played:
        push = d["a"] < PUSH_ACTIONS
        rows.append(d["x"][push][:, PUSH].astype(np.float64))
        groups.append(d["group"][push] + at)
        at += int(d["group"].max(initial=-1)) + 1
    return np.concatenate(rows), np.concatenate(groups)


def pull_outside(
    items: Sequence[dict[str, Any]], d: dict[str, Any], rng: np.random.Generator
) -> dict[str, Any] | None:
    """실물 당기기 걸음 가운데 트윈의 당기기 걸음들 밖에 있는 몫과 가장 다른 칸들. 당기기 걸음끼리, 당기기 칸으로만 견준다.
    실물이나 트윈에 당기기 걸음이 없으면 None이다. 밖에 있는 걸음에서는 값 망의 당기기 판단을 믿을 수 없다 (트윈이 그런 걸음을 내지
    않았다: 실물의 무엇이 트윈과 다른지를 가리키는 칸이 같이 나온다)."""
    real = [i["x"][i["a"] >= PUSH_ACTIONS] for i in items]
    real = np.concatenate(real).astype(np.float64) if real else np.zeros((0, sn.SIZE))
    pulling = d["a"] >= PUSH_ACTIONS
    twin, group = d["x"][pulling].astype(np.float64), d["group"][pulling]
    if not len(real) or len(twin) < 2:
        return None
    out = outside(real[:, PULL], twin[:, PULL], group, rng)
    return {
        "share": round(out["share"], 4),
        "steps": len(real),
        "twin_steps": len(twin),
        "limit": round(out["limit"], 4),
        "real_median": round(out["real_median"], 4),
        "twin_median": round(out["twin_median"], 4),
        "unlike": [[PULL_NAMES[k], round(part, 4)] for k, part in out["unlike"]],
    }


def pull_twin(
    straight: Sequence[str], d: dict[str, Any], jobs: int, reward: sn.Reward, ends: bool = False
) -> tuple[dict[str, Any], str]:
    """실물 당기기 걸음과 견줄 트윈의 걸음들과 그 이름. 옆에서 보지 않고 바로 문 판의 기록(straight의 폴더들, `straight.sh`)이 있으면
    그것을 실물 판 프로그램의 눈으로 읽은 것이고("straight"), 없으면 견줄 탑의 판(d) 그대로다 ("looked": 옆에서 보고 문 판을 트윈의
    눈으로 읽은 것이라 실물 판 프로그램의 차례도 눈도 아니다)."""
    folders = [f for f in straight if ef.part_files([f])]
    if not folders:
        return d, "looked"
    return ef.dataset(folders, 1, jobs, reward, eyes="real", ends=ends), "straight"


def spread(policy: sn.QPolicy, x: NDArray[Any]) -> F:
    """걸음마다, 망들이 밀기 단계의 손짓에 매긴 값이 서로 얼마나 다른가 (손짓마다의 표준편차의 평균)."""
    q = policy.values(np.asarray(x, dtype=np.float32))
    return np.asarray(q[..., :PUSH_ACTIONS].std(axis=0).mean(axis=-1), dtype=np.float64)


def wanted(
    have: dict[str, int],
    out: dict[str, Any],
    layers: dict[int, float],
    real_layers: set[int],
    doubt: tuple[float, float],
    twin_have: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """잰 것들에서 다음 실물 판에 얻을 것을 차례대로: 하나도 없는 종류, 정책이 손대는데 실물 기록이 없는 층, 트윈 밖의 실물, 망이 갈리는 곳.

    그 뒤에 실물 판으로는 못 얻는 것 둘: 실물 판 프로그램에 없는 걸음, 트윈에 없는 일 (twin_have에서 0인 것)."""
    no_twin = [k for k, n in (twin_have or {}).items() if n == 0]
    wants: list[dict[str, Any]] = [
        {"what": k, "why": "실물 기록이 하나도 없다", "have": 0, "from": "run"}
        for k, n in have.items()
        if n == 0 and k not in PHASELESS and k not in no_twin
    ]
    missing = sorted(k for k in layers if k not in real_layers)
    share = sum(layers[k] for k in missing)
    if missing and share >= 0.1:
        wants.append(
            {
                "what": f"{', '.join(str(k) for k in missing)}층의 밀기",
                "why": f"트윈에서 정책이 손대는 시도의 {share:.0%}가 이 층들인데 실물 기록이 없다",
                "have": 0,
                "from": "run",
            }
        )
    if out["share"] >= 0.2:
        names = ", ".join(f"{NAMES[k]} {part:.0%}" for k, part in out["unlike"])
        wants.append(
            {
                "what": "트윈에 없는 상황의 실물 밀기를 더",
                "why": f"실물 밀기 걸음의 {out['share']:.0%}가 트윈 걸음들 밖이다 (트윈 걸음끼리는 {100 - FAR:.0f} %."
                f" 다른 칸: {names})",
                "have": have["밀기 걸음"],
                "from": "run",
            }
        )
    if doubt[0] >= 1.5 * doubt[1]:
        wants.append(
            {
                "what": "실물 밀기의 끝 (같은 상황을 여러 번)",
                "why": f"실물 걸음에서 망들의 값이 트윈 걸음에서보다 {doubt[0] / max(doubt[1], 1e-9):.1f}배 갈린다",
                "have": have["밀기 걸음"],
                "from": "run",
            }
        )
    wants += [
        {
            "what": k,
            "why": "실물 판 프로그램에 이 걸음이 없다 (트윈에만 있다)",
            "have": 0,
            "from": "code",
        }
        for k in PHASELESS
        if have.get(k, 0) == 0
    ]
    wants += [
        {
            "what": k,
            "why": "트윈에 이 일이 없다: 배우는 환경에 넣기 전에는 실물 기록이 있어도 배우는 데 못 쓴다",
            "have": have.get(k, 0),
            "from": "twin",
        }
        for k in no_twin
    ]
    return wants


def games_of(rows: tuple[Rows, Rows, Rows]) -> list[str]:
    return sorted({r["game"] for part in rows for r in part})


def gained(
    before: dict[str, Any] | None, rows: tuple[Rows, Rows, Rows], now: float
) -> list[dict[str, Any]]:
    """앞서 셈한 목록(같은 파일) 뒤로 새로 오른 실물 판이 가져온 종류를 이어 적는다: 청한 것이 돌아왔는지의 기록이다.

    rows는 (밀기 시도들, 당기기들, 놓기들)이고 줄마다 판 이름(game)이 있다. 앞 목록이 본 판(games)에 없는 판의 것만 센다: 같은
    판을 세는 법이 달라져 늘어난 수는 들어온 것이 아니다. 앞 목록에 본 판이 안 적혀 있으면(옛 꼴) 이번을 바탕으로 삼는다."""
    if before is None:
        return []
    got = list(before.get("gained", []))
    if "games" not in before:
        return got
    known = set(before["games"])

    def unseen(part: Rows) -> Rows:
        return [r for r in part if r["game"] not in known]

    fresh = (unseen(rows[0]), unseen(rows[1]), unseen(rows[2]))
    total = kinds(*rows)
    for k, n in kinds(*fresh).items():
        if n > 0:
            got.append(
                {
                    "what": k,
                    "was": total[k] - n,
                    "now": total[k],
                    "at": now,
                    "asked_with": before.get("fit", ""),
                    "games": games_of(fresh),
                }
            )
    return got


def compute(
    fit: str,
    real_file: str,
    twin_dir: str,
    out_file: str,
    jobs: int = 3,
    seed: int = 0,
    straight: Sequence[str] = (),
    taught: Sequence[str] = (),
) -> dict[str, Any]:
    """목록을 셈해 out_file에 쓰고 돌려준다. 그 파일이 이미 있으면 그 뒤로 실물에서 더 들어온 종류를 이어 적는다.
    straight는 옆에서 보지 않고 바로 문 트윈 판의 폴더들이다 (있으면 실물 당기기 걸음을 그것과 견준다, `pull_twin`). taught는 그 값
    망이 배운 트윈 기록의 폴더들이다: 실물 걸음이 트윈 밖인지는 이것과 그 값 망이 둔 판(twin_dir)을 합쳐 본다."""
    rng = np.random.default_rng(seed)
    reward = sn.Reward()
    book = json.loads(Path(real_file).read_text(encoding="utf-8"))
    rows: tuple[Rows, Rows, Rows] = (book["tries"], book.get("pulls", []), book.get("places", []))
    have = kinds(*rows)
    # 값 망이 배운 눈으로 읽는다 (끝면 층만 읽는 눈으로 배운 망이면 실물도 트윈도 그 눈의 줄을 쓴다)
    policy = sn.QPolicy(Path(fit) / "q.npz")
    items, real_meta = ef.real_items(real_file, 1, reward, policy.ends)
    # 트윈 밖인지는 밀기 걸음끼리 견준다: 시도에 붙은 당기기 걸음은 뺀다
    pushed = [i["a"] < PUSH_ACTIONS for i in items]
    real = np.concatenate([i["x"][k] for i, k in zip(items, pushed, strict=True)]).astype(
        np.float64
    )
    d = ef.dataset([twin_dir], 1, jobs, reward, ends=policy.ends)
    twin = d["x"][d["a"] < PUSH_ACTIONS].astype(np.float64)
    learned = [f for f in taught if ef.part_files([f])]
    more = [ef.dataset(learned, 1, jobs, reward, ends=policy.ends)] if learned else []
    known, group = push_steps(d, *more)
    out = outside(real[:, PUSH], known, group, rng)
    doubt = (float(np.median(spread(policy, real))), float(np.median(spread(policy, twin))))
    touched: dict[int, float] = {}
    for m in d["meta"]:
        touched[int(m["layer"])] = touched.get(int(m["layer"]), 0.0) + 1.0 / len(d["meta"])
    real_layers = {int(m["layer"]) for m in real_meta}
    twin_have = twin_kinds(d, *more)
    by_try, at = [], 0
    for k, m in zip(pushed, real_meta, strict=True):
        n = int(k.sum())
        by_try.append(
            {
                "game": m["game"],
                "layer": m["layer"],
                "result": m["result"],
                "steps": n,
                "outside": int(out["far"][at : at + n].sum()),
            }
        )
        at += n
    pulled, pulled_as = pull_twin(straight, d, jobs, reward, policy.ends)
    apart = pull_outside(items, pulled, rng)
    if apart is not None:
        apart["twin"] = pulled_as
    old = Path(out_file)
    before = json.loads(old.read_text(encoding="utf-8")) if old.exists() else None
    made = time.time()
    note = {
        "made": made,
        "fit": Path(fit).name,
        "real": str(real_file),
        "twin": Path(twin_dir).name,
        "have": have,
        "twin_have": twin_have,
        "games": games_of(rows),
        "real_layers": sorted(real_layers),
        "twin_layer_share": {str(k): round(v, 4) for k, v in sorted(touched.items())},
        "outside": {
            "share": round(out["share"], 4),
            "among_twin": round(1.0 - FAR / 100.0, 4),
            "limit": round(out["limit"], 4),
            "real_median": round(out["real_median"], 4),
            "twin_median": round(out["twin_median"], 4),
            "unlike": [[NAMES[k], round(part, 4)] for k, part in out["unlike"]],
            "steps": len(real),
            "twin_steps": len(known),
            "by_try": by_try,
        },
        "pull_outside": apart,
        "doubt": {"real_median": round(doubt[0], 4), "twin_median": round(doubt[1], 4)},
        "wants": wanted(have, out, touched, real_layers, doubt, twin_have),
        "gained": gained(before, rows, made),
    }
    old.write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    return note


def told(note: dict[str, Any]) -> str:
    """셈한 목록을 사람이 읽는 글로."""
    o = note["outside"]
    lines = [
        f"실물 기록: {', '.join(f'{k} {n}' for k, n in note['have'].items())}",
        f"실물 밀기 걸음 {o['steps']}개 가운데 트윈 걸음들 밖 {o['share']:.0%} (트윈 걸음끼리는 {o['among_twin']:.0%})"
        f" | 망들의 갈림 실물 {note['doubt']['real_median']:.3f}, 트윈 {note['doubt']['twin_median']:.3f}",
    ]
    lines += [
        f"  {t['layer']}층 ({t['result']}, {t['game'][:19]}): 걸음 {t['steps']}개 가운데 밖 {t['outside']}개"
        for t in o["by_try"]
    ]
    if (p := note.get("pull_outside")) is not None:
        names = ", ".join(f"{name} {part:.0%}" for name, part in p["unlike"])
        beside = (
            "바로 문 판을 실물 눈으로 읽은 것"
            if p.get("twin") == "straight"
            else "옆에서 보고 문 판: 실물 판 프로그램의 차례와 눈이 아니다"
        )
        lines.append(
            f"실물 당기기 걸음 {p['steps']}개 가운데 트윈 당기기 걸음 {p['twin_steps']}개({beside})의 밖"
            f" {p['share']:.0%}" + (f" (가장 다른 칸: {names})" if p["share"] > 0.0 else "")
        )
    for who, title in (
        ("run", "다음 실물 판에서 얻을 것"),
        ("code", "실물 판 프로그램에 없는 것"),
        ("twin", "트윈에 없는 것"),
    ):
        mine = [w for w in note["wants"] if w["from"] == who]
        if mine or who == "run":
            lines.append(f"{title}:")
        lines += [f"  {i}. {w['what']}: {w['why']}" for i, w in enumerate(mine, start=1)]
    if note["gained"]:
        lines.append("청한 뒤 실물에서 들어온 것:")
        lines += [
            f"  {g['what']}: {g['was']} → {g['now']} ({g['asked_with']}으로 청함, 판 {len(g.get('games', []))}개)"
            for g in note["gained"]
        ]
    return "\n".join(lines)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("fit", help="값 망을 배운 폴더 (q.npz가 있는 곳)")
    a.add_argument("real", help="실물 밀기 기록 (real_judge.py tries가 쓴 파일)")
    a.add_argument("twin", help="그 값 망을 트윈의 견줄 탑에서 돌린 판 폴더")
    a.add_argument("--out", required=True)
    a.add_argument("--jobs", type=int, default=3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument(
        "--straight", nargs="*", default=[], help="옆에서 보지 않고 바로 문 트윈 판의 폴더들"
    )
    a.add_argument("--taught", nargs="*", default=[], help="그 값 망이 배운 트윈 기록의 폴더들")
    o = a.parse_args()
    note = compute(o.fit, o.real, o.twin, o.out, o.jobs, o.seed, o.straight, o.taught)
    print(told(note))
    print(f"→ {o.out}")


if __name__ == "__main__":
    sys.exit(main())
