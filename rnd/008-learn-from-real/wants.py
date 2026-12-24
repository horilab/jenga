"""다음 실물 판에서 얻을 것을, 지금 가진 기록에서 세고 셈해 뽑는다 (갈래 008).

사용자 (12-24): "스스로 배우고 학습하다가 아 이건 진짜 실물데이터가 필요한데 싶으면 그것만 나한테 실물테스트 실물데이터좀 모아보자 이러고
실물데이터 모이면 다시 돌면서 점점 좋아지는 구조야?"

손으로 적는 목록이 아니다. 넷을 파일에서 잰다.

1. 없는 종류: 값 망이 고르는 일(밀기, 옆에서 보기, 당기기, 놓기)과 시도의 끝마다 실물 기록이 몇 개인가. 0인 것이 먼저다.
2. 안 가 본 층: 트윈의 견줄 판에서 정책이 손을 댄 층 가운데 실물 기록이 없는 층과, 정책이 그 층에 손대는 몫.
3. 트윈 밖의 실물: 실물 걸음의 칸에서 가장 가까운 트윈 걸음까지의 거리를, 트윈 걸음이 다른 시도의 트윈 걸음까지 가는 거리와 견준다.
   그 거리의 95 % 자리보다 먼 실물 걸음은 트윈이 못 내는 실물이다: 어느 칸이 다른지도 같이 낸다.
4. 값 망이 갈리는 곳: 실물 걸음에서 망들이 내는 값의 흩어짐을 트윈 걸음에서의 흩어짐과 견준다.

    python wants.py <값 망 fit 폴더> <실물 기록 json> <트윈 견줄 판 폴더> --out <real-wants.json>

실물 기록은 `real_judge.py tries`가 쓴 파일이다. 지금 그 꼴에 담기는 것은 밀기 걸음뿐이다: 실물 판 프로그램(갈래 007)이 걸음마다
적는 것이 밀기뿐이라, 옆에서 보기, 당기기, 놓기의 실물 걸음은 0으로 센다. 목록은 둘로 가른다: 지금 프로그램으로 실물 판을 하면 얻는
것(`from: run`)과, 적는 길부터 만들어야 하는 것(`from: code`).
"""

import argparse
import json
import sys
import time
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
FAR = 95.0
"""트윈 걸음끼리의 거리에서 이 자리(%)보다 멀면 트윈 밖으로 센다"""
PHASELESS = ("옆에서 본 걸음", "당기기 걸음", "탑 위에 놓기")
"""실물 판 프로그램이 걸음마다 적지 않아, 학습 꼴로 옮길 기록이 없는 일들"""


def kinds(tries: list[dict[str, Any]]) -> dict[str, int]:
    """실물 기록의 종류마다 수."""
    ended = [t for t in tries if len(t["actions"]) == len(t["reads"])]
    return {
        "밀기 걸음": sum(len(t["actions"]) for t in tries),
        "그만둔 끝을 아는 밀기": sum(t["result"] == "left" for t in ended),
        "물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도": sum(
            t["result"] in ("out", "fell", "let-go") for t in ended
        ),
        "배운 정책이 둔 시도": sum(t["who"] == "real-q" for t in tries),
        **dict.fromkeys(PHASELESS, 0),
    }


def nearest(
    a: F, b: F, a_group: NDArray[Any] | None = None, b_group: NDArray[Any] | None = None
) -> F:
    """a의 줄마다 b에서 가장 가까운 줄까지의 거리와 그 줄의 번호 (묶음을 주면 같은 묶음의 줄은 뺀다)."""
    out = np.zeros((len(a), 2))
    for i in range(0, len(a), 256):
        d = np.sqrt(((a[i : i + 256, None, :] - b[None, :, :]) ** 2).sum(axis=2))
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
) -> list[dict[str, Any]]:
    """잰 것들에서 다음 실물 판에 얻을 것을 차례대로: 하나도 없는 종류, 정책이 손대는데 실물 기록이 없는 층, 트윈 밖의 실물, 망이 갈리는 곳."""
    wants: list[dict[str, Any]] = [
        {"what": k, "why": "실물 기록이 하나도 없다", "have": 0, "from": "run"}
        for k, n in have.items()
        if n == 0 and k not in PHASELESS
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
            "why": "실물 판 프로그램이 이 걸음을 적지 않는다: 적는 길부터 만든다",
            "have": 0,
            "from": "code",
        }
        for k in PHASELESS
        if have.get(k, 0) == 0
    ]
    return wants


def gained(before: dict[str, Any] | None, have: dict[str, int], now: float) -> list[dict[str, Any]]:
    """앞서 셈한 목록(같은 파일)이 있으면, 그 뒤로 실물에서 더 들어온 종류를 이어 적는다: 청한 것이 돌아왔는지의 기록이다."""
    if before is None:
        return []
    got = list(before.get("gained", []))
    for k, n in have.items():
        was = int(before.get("have", {}).get(k, 0))
        if n > was:
            got.append(
                {"what": k, "was": was, "now": n, "at": now, "asked_with": before.get("fit", "")}
            )
    return got


def compute(
    fit: str, real_file: str, twin_dir: str, out_file: str, jobs: int = 3, seed: int = 0
) -> dict[str, Any]:
    """목록을 셈해 out_file에 쓰고 돌려준다. 그 파일이 이미 있으면 그 뒤로 실물에서 더 들어온 종류를 이어 적는다."""
    rng = np.random.default_rng(seed)
    reward = sn.Reward()
    tries = json.loads(Path(real_file).read_text(encoding="utf-8"))["tries"]
    have = kinds(tries)
    items, real_meta = ef.real_items(real_file, 1, reward)
    real = np.concatenate([i["x"] for i in items]).astype(np.float64)
    d = ef.dataset([twin_dir], 1, jobs, reward)
    pushing = d["a"] < PUSH_ACTIONS
    twin, group = d["x"][pushing].astype(np.float64), d["group"][pushing]
    out = outside(real[:, PUSH], twin[:, PUSH], group, rng)
    policy = sn.QPolicy(Path(fit) / "q.npz")
    doubt = (float(np.median(spread(policy, real))), float(np.median(spread(policy, twin))))
    touched: dict[int, float] = {}
    for m in d["meta"]:
        touched[int(m["layer"])] = touched.get(int(m["layer"]), 0.0) + 1.0 / len(d["meta"])
    real_layers = {int(m["layer"]) for m in real_meta}
    by_try, at = [], 0
    for item, m in zip(items, real_meta, strict=True):
        n = len(item["a"])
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
    old = Path(out_file)
    before = json.loads(old.read_text(encoding="utf-8")) if old.exists() else None
    made = time.time()
    note = {
        "made": made,
        "fit": Path(fit).name,
        "real": str(real_file),
        "twin": Path(twin_dir).name,
        "have": have,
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
            "twin_steps": len(twin),
            "by_try": by_try,
        },
        "doubt": {"real_median": round(doubt[0], 4), "twin_median": round(doubt[1], 4)},
        "wants": wanted(have, out, touched, real_layers, doubt),
        "gained": gained(before, have, made),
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
    for who, title in (("run", "다음 실물 판에서 얻을 것"), ("code", "적는 길부터 만들 것")):
        lines.append(f"{title}:")
        mine = [w for w in note["wants"] if w["from"] == who]
        lines += [f"  {i}. {w['what']}: {w['why']}" for i, w in enumerate(mine, start=1)]
    if note["gained"]:
        lines.append("청한 뒤 실물에서 들어온 것:")
        lines += [
            f"  {g['what']}: {g['was']} → {g['now']} ({g['asked_with']}으로 청함)"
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
    o = a.parse_args()
    print(told(compute(o.fit, o.real, o.twin, o.out, o.jobs, o.seed)))
    print(f"→ {o.out}")


if __name__ == "__main__":
    sys.exit(main())
