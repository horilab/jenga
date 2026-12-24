"""같은 탑에서 둔 두 견줌을 탑마다 짝지어 견준다 (갈래 008).

견줌 하나의 "48판 가운데 33판"은 탑 뽑기와 한 판의 운이 섞인 숫자다. 그래서 두 정책의 "33 대 27"만으로는 어느 쪽이 나은지 모른다.
같은 씨앗의 탑에서 둔 두 정책은 탑마다 짝이 지어진다: 한쪽만 해낸 탑의 수 둘(a, b)을 세면, 두 정책이 같을 때 그 둘은 동전
던지기와 같으므로 "우연히 이만큼 갈릴 확률"이 나온다 (양쪽 부호 검정). 고리(`loop.sh`)가 새 값 망을 지금 쓰는 것과 이 셈으로 견준다.

    python pairs.py <견줌 폴더 A> <견줌 폴더 B> [<견줌 폴더 C> ...]    # A를 나머지 하나하나와 견준다

판마다의 셈은 `extract.py show`의 표와 같다: 톡은 시도로 세지 않고, 톡에 다른 블록이 떨어진 판도 진 판이다."""

import argparse
import json
from math import comb
from pathlib import Path
from typing import Any

import numpy as np

# 견주는 것: (적어 둔 이름, 글)
KEYS = (
    ("reach2", "둘을 뺄 때까지 안 떨어뜨림"),
    ("goal", "선 채 둘 넘게 뺌"),
    ("stood", "떨어뜨리지 않고 끝남"),
)


def games(folder: str | Path) -> dict[int, dict[str, Any]]:
    """견줌 폴더의 조각들에서 탑(씨앗)마다의 끝을 센다."""
    every: list[dict[str, Any]] = []
    for part in sorted(Path(folder).glob("part-*.npz")):
        with np.load(part) as z:
            every += json.loads(str(z["meta"]))
    if not every:
        raise FileNotFoundError(f"{folder}에 조각이 없다")
    per: dict[int, list[dict[str, Any]]] = {}
    for m in every:
        per.setdefault(int(m["seed"]), []).append(m)
    got: dict[int, dict[str, Any]] = {}
    for seed, ms in per.items():
        outs = sum(1 for m in ms if m["result"] == "out" and not m.get("tap"))
        down = any(m["result"] == "fell" for m in ms)
        got[seed] = {
            "outs": outs,
            "reach2": outs >= 2,
            "goal": outs >= 2 and not down,
            "stood": not down,
        }
    return got


def sign_p(a: int, b: int) -> float:
    """한쪽만 해낸 탑이 a개와 b개일 때, 두 정책이 같은데도 이만큼 넘게 갈릴 확률 (양쪽 부호 검정)."""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(a, b) + 1))
    return min(1.0, tail / 2 ** (n - 1))


def compare(a: dict[int, dict[str, Any]], b: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """둘 다 둔 탑만 짝짓는다. 견주는 것마다 a만, b만, 둘 다, 둘 다 아닌 탑의 수와 우연히 그만큼 갈릴 확률."""
    common = sorted(set(a) & set(b))
    got: dict[str, Any] = {"towers": len(common)}
    for key, _ in KEYS:
        only_a = sum(1 for s in common if a[s][key] and not b[s][key])
        only_b = sum(1 for s in common if b[s][key] and not a[s][key])
        both = sum(1 for s in common if a[s][key] and b[s][key])
        got[key] = {
            "a": only_a,
            "b": only_b,
            "both": both,
            "neither": len(common) - only_a - only_b - both,
            "p": sign_p(only_a, only_b),
        }
    diff = np.array([a[s]["outs"] - b[s]["outs"] for s in common], dtype=np.float64)
    got["outs_diff"] = float(diff.mean()) if len(diff) else 0.0
    got["outs_se"] = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
    return got


def say(name_a: str, name_b: str, got: dict[str, Any]) -> list[str]:
    lines = [f"{name_a} 대 {name_b}: 같은 탑 {got['towers']}개"]
    for key, label in KEYS:
        r = got[key]
        lines.append(
            f"  {label}: {name_a}만 {r['a']}, {name_b}만 {r['b']}, 둘 다 {r['both']}, 둘 다 아님 {r['neither']}"
            f" | 우연히 이만큼 갈릴 확률 {r['p']:.2f}"
        )
    lines.append(
        f"  빼낸 수의 차 (탑마다, {name_a} − {name_b}): 평균 {got['outs_diff']:+.2f} ± {got['outs_se']:.2f}"
    )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("first", help="견줌 폴더 A")
    ap.add_argument("others", nargs="+", help="A와 견줄 견줌 폴더들")
    o = ap.parse_args()
    a = games(o.first)
    for other in o.others:
        print("\n".join(say(Path(o.first).name, Path(other).name, compare(a, games(other)))))


if __name__ == "__main__":
    main()
