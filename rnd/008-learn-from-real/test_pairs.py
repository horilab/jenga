"""같은 탑에서 둔 두 견줌을 짝지어 견주는 셈의 시험 (`pairs.py`).

"48판 가운데 33판 대 27판"은 탑 뽑기와 한 판의 운이 섞인 숫자라 그것만으로는 어느 쪽이 나은지 모른다. 같은 씨앗의 탑에서 둔
두 정책은 탑마다 짝이 지어지므로, 한쪽만 해낸 탑의 수 둘이 우연히 그만큼 갈릴 확률을 같이 낸다."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pairs  # noqa: E402


def attempt(seed: int, result: str, tap: bool = False) -> dict[str, Any]:
    return {"seed": seed, "result": result, **({"tap": True} if tap else {})}


def write(folder: Path, meta: list[dict[str, Any]], name: str = "part-0900000.npz") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / name, meta=np.array(json.dumps(meta)))
    return folder


def test_sign_p_is_the_chance_that_equal_policies_split_this_far() -> None:
    assert pairs.sign_p(0, 0) == 1.0
    assert pairs.sign_p(5, 5) == 1.0
    # 열 탑이 모두 한쪽으로: 동전 열 번이 모두 같은 면 = 2 / 2^10
    assert pairs.sign_p(10, 0) == pytest.approx(2 / 1024)
    assert pairs.sign_p(0, 10) == pytest.approx(2 / 1024)
    # 아홉 대 하나: (1 + 10) * 2 / 2^10
    assert pairs.sign_p(9, 1) == pytest.approx(22 / 1024)


def test_games_count_like_the_show_table(tmp_path: Path) -> None:
    meta = [
        # 탑 1: 둘을 빼고 서 있다
        attempt(1, "out"),
        attempt(1, "left"),
        attempt(1, "out"),
        # 탑 2: 둘을 뺀 뒤에 떨어뜨렸다 (둘을 뺄 때까지는 안 떨어뜨렸다)
        attempt(2, "out"),
        attempt(2, "out"),
        attempt(2, "fell"),
        # 탑 3: 톡에 다른 블록이 떨어졌다. 톡은 시도로 세지 않지만 진 판이다
        attempt(3, "out", tap=True),
        attempt(3, "fell", tap=True),
        attempt(3, "out"),
    ]
    got = pairs.games(write(tmp_path / "a", meta))
    assert got[1] == {"outs": 2, "reach2": True, "goal": True, "stood": True}
    assert got[2] == {"outs": 2, "reach2": True, "goal": False, "stood": False}
    assert got[3] == {"outs": 1, "reach2": False, "goal": False, "stood": False}


def test_games_read_every_part_and_refuse_an_empty_folder(tmp_path: Path) -> None:
    folder = write(tmp_path / "a", [attempt(1, "out")])
    write(folder, [attempt(2, "left")], "part-0900040.npz")
    assert sorted(pairs.games(folder)) == [1, 2]
    (tmp_path / "none").mkdir()
    with pytest.raises(FileNotFoundError):
        pairs.games(tmp_path / "none")


def test_compare_pairs_only_the_towers_both_played(tmp_path: Path) -> None:
    a = pairs.games(
        write(
            tmp_path / "a",
            [
                *[attempt(1, "out")] * 2,  # a만 해냄
                *[attempt(2, "out")] * 2,  # 둘 다 해냄
                attempt(3, "left"),  # 둘 다 못 함
                attempt(4, "fell"),  # b만 해냄, a는 떨어뜨림
                *[attempt(9, "out")] * 2,  # b에는 없는 탑
            ],
        )
    )
    b = pairs.games(
        write(
            tmp_path / "b",
            [
                attempt(1, "left"),
                *[attempt(2, "out")] * 2,
                attempt(3, "left"),
                *[attempt(4, "out")] * 3,
            ],
        )
    )
    got = pairs.compare(a, b)
    assert got["towers"] == 4
    assert got["goal"] == {"a": 1, "b": 1, "both": 1, "neither": 1, "p": 1.0}
    assert got["stood"]["a"] == 0 and got["stood"]["b"] == 1 and got["stood"]["both"] == 3
    # 빼낸 수의 차: (2 - 0) + (2 - 2) + (0 - 0) + (0 - 3) = -1, 네 탑의 평균
    assert got["outs_diff"] == pytest.approx(-0.25)
    lines = pairs.say("새", "옛", got)
    assert "같은 탑 4개" in lines[0]
    assert any("선 채 둘 넘게" in line and "새만 1" in line and "옛만 1" in line for line in lines)
