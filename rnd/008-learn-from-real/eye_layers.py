"""판의 눈이 블록마다 읽은 간 양에서, 위층이 간 양을 층의 꼴마다 다시 낸다 (판 기록 읽기만: 판 프로그램은 안 고친다).

손목 카메라(D405)는 무늬가 있어야 깊이를 읽는다. 카메라에서 보면 미는 층과 홀짝이 같은 층은 블록의 끝면(줄무늬)이 보이고, 다른
층은 긴 옆면(민무늬) 하나가 층을 가린다. 12-23의 여섯 밀기 가운데 아무것도 안 끌려온 9층 밀기에서 눈의 값이 -0.2 ~ 7.4 mm로
튀었는데, 끝면이 보이는 층만으로 다시 내면 -0.4 ~ 0.1 mm였다 (log 12-25 저녁). 판의 눈(007 `tower_feel.py`)은 위층 모두에서 가장
크게 간 층의 값을 낸다. 여기서는 걸음 기록(`tool/steps.jsonl`의 faces)에서 그 값을 꼴마다 따로 내어, 판마다 두 읽기를 견줘 적는다.

끝면 층도 블록 하나가 틀리게 읽히면 튄다 (같은 날 11층 밀기: 13층에서 블록 둘만 읽혔고 하나가 -22 mm였다). 그래서 답으로 쓸
값(sure: SmolVLA에게 실물 걸음의 "본 것"으로 가르치고 견주는 값)은 서로 맞는 블록이 둘 넘게 읽힌 끝면 층만으로 낸다 (`AGREE_MM`).

    python eye_layers.py <판 폴더> [<판 폴더> ...]
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

KINDS = {
    "all": (0, 1),
    "end": (0,),
    "side": (1,),
}  # 미는 층에서 몇 층 위인가의 홀짝: 짝이면 끝면이 보인다
Span = tuple[float, float, float]
# 한 층의 블록들이 이보다 크게 벌어져 읽히면 한쪽이 틀리게 읽힌 것으로 본다. 12-23의 여섯 밀기에서, 아무것도 안 움직인 아래의 끝면
# 층 323개(층·걸음)의 블록 사이 벌어짐은 가운데 0.27 mm, 가장 큼 1.37 mm였다: 그 두 배쯤이다. 끌려온 위층의 벌어짐은 8·10층
# 밀기에서 1.0·1.5 mm, 7층 밀기에서 4.2 mm까지였고, 틀리게 읽힌 11층 밀기의 13층은 20 mm를 넘었다
AGREE_MM = 3.0


def by_layer(
    faces: Mapping[str, float | None] | None, agree_mm: float | None = None
) -> dict[int, float]:
    """층마다 블록들이 간 양의 가운데 값 [mm]. 블록 이름은 "층/칸"이고, 못 읽은 블록(None)은 뺀다.

    agree_mm를 주면 믿을 층만 남긴다: 블록이 둘 넘게 읽혔고, 둘만 읽혔으면 그 둘이 agree_mm 안으로 맞는 층 (블록 하나는 견줄 데가
    없고, 어긋난 둘의 가운데 값은 어느 블록의 것도 아니다. 셋이면 가운데 값이 틀린 하나를 버린다).
    """
    by: dict[int, list[float]] = {}
    for name, value in (faces or {}).items():
        if value is None or not math.isfinite(value):
            continue
        by.setdefault(int(name.split("/")[0]), []).append(float(value))
    if agree_mm is not None:
        by = {
            layer: values
            for layer, values in by.items()
            if len(values) > 2 or (len(values) == 2 and abs(values[0] - values[1]) <= agree_mm)
        }
    return {layer: float(np.median(values)) for layer, values in sorted(by.items())}


def _most(
    faces: Mapping[str, float | None] | None,
    layer: int,
    kind: str,
    agree_mm: float | None,
    up: bool,
) -> float:
    odd = KINDS[kind]
    got = [
        value
        for k, value in by_layer(faces, agree_mm).items()
        if (k > layer if up else k < layer) and (k - layer) % 2 in odd
    ]
    return max(got) if got else math.nan


def above(
    faces: Mapping[str, float | None] | None,
    layer: int,
    kind: str = "end",
    agree_mm: float | None = None,
) -> float:
    """미는 층(layer) 위의 층들 가운데 가장 크게 간 층의 값 [mm]. 그런 층이 없으면 nan.

    kind: all은 위층 모두 (판의 눈과 같은 셈), end는 끝면이 보이는 층만, side는 긴 옆면만 보이는 층만. agree_mm은 `by_layer`.
    """
    return _most(faces, layer, kind, agree_mm, True)


def below(
    faces: Mapping[str, float | None] | None,
    layer: int,
    kind: str = "end",
    agree_mm: float | None = None,
) -> float:
    """미는 층 아래의 층들 가운데 가장 크게 간 층의 값 [mm] (`above`와 같은 셈)."""
    return _most(faces, layer, kind, agree_mm, False)


def spans(steps: Sequence[Mapping[str, Any]], layer: int) -> dict[str, Span | None]:
    """밀기 하나의 걸음들에서 읽기마다 (가장 작음, 가장 큼, 마지막 읽기) [mm]. 읽기가 하나도 없으면 None.

    eye는 기록의 above_mm(판의 눈이 낸 값), end와 side는 faces에서 다시 낸 값, sure는 end 가운데 믿을 층만의 값이다.
    """
    lines = {
        "eye": [math.nan if s.get("above_mm") is None else float(s["above_mm"]) for s in steps],
        "end": [above(s.get("faces"), layer, "end") for s in steps],
        "side": [above(s.get("faces"), layer, "side") for s in steps],
        "sure": [above(s.get("faces"), layer, "end", AGREE_MM) for s in steps],
    }
    out: dict[str, Span | None] = {}
    for name, line in lines.items():
        read = [round(v, 3) for v in line if math.isfinite(v)]
        out[name] = (min(read), max(read), read[-1]) if read else None
    return out


def pushes_of(game: Path) -> list[dict[str, Any]]:
    """판 폴더의 걸음 기록(`tool/steps.jsonl`)을 밀기로 가른다: 걸음 번호가 1로 돌아가는 데가 새 밀기다.

    걸음 기록에는 판 프로그램이 센 시도 번호가 없어, n은 걸음 기록에서의 차례다 (톡도 한 줄이다). 끝(verdict)은 그 밀기의
    마지막 걸음에 적힌 것이다. 원본 장(`camera/`)은 읽지 않는다: 장을 NAS로 옮긴 판에서도 표가 나온다."""
    record = game / "tool/steps.jsonl"
    if not record.is_file():
        return []
    rows = [
        json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
    return [
        {
            "n": n,
            "layer": int(rows[a]["layer"]),
            "index": int(rows[a]["index"]),
            "verdict": rows[b - 1]["verdict"],
            "steps": rows[a:b],
        }
        for n, (a, b) in enumerate(pairwise(first), start=1)
    ]


def _cell(value: float | None) -> str:
    return "    -" if value is None or not math.isfinite(value) else f"{value:5.1f}"


def _span(span: Span | None) -> str:
    return "-" if span is None else f"{span[0]:.1f} ~ {span[1]:.1f}, 끝 {span[2]:.1f}"


def main(argv: Sequence[str]) -> int:
    table = []
    for folder in argv:
        game = Path(folder)
        for p in pushes_of(game):
            layer, steps = p["layer"], p["steps"]
            print(
                f"== {game.name[:19]} 밀기 {p['n']}: {layer}층 {p['index']:+d} (끝 {p['verdict']}, {len(steps)}걸음)"
            )
            print("  밀대 깊이     " + " ".join(_cell(s.get("at_mm")) for s in steps))
            print("  눈의 값       " + " ".join(_cell(s.get("above_mm")) for s in steps))
            for kind, agree, name in (
                ("end", None, "끝면 층만    "),
                ("end", AGREE_MM, "  믿을 층만  "),
                ("side", None, "긴 옆면 층만 "),
            ):
                line = (_cell(above(s.get("faces"), layer, kind, agree)) for s in steps)
                print(f"  {name} " + " ".join(line))
            table.append((game.name[:19], p["n"], layer, p["verdict"], spans(steps, layer)))
    print()
    print("| 판 | 밀기 | 층 | 끝 | 눈의 값 [mm] | 끝면 층만 | 그 가운데 믿을 층만 | 긴 옆면 층만 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, n, layer, verdict, span in table:
        cells = " | ".join(_span(span[k]) for k in ("eye", "end", "sure", "side"))
        print(f"| {name} | {n} | {layer} | {verdict} | {cells} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
