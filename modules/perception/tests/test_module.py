"""보기 모듈의 답 고르기 (2026-12-12 실물 묶음): 먼 보기는 버티기 → 분할 → 블록, 바뀜 보기는 `ChangeLooks`로 간다.
책상 고침이 한계를 넘은 버티기는 블록을 내지 않는다. 볼 곳은 장면이 있으면 그 둘레, 없으면 값 파일 탑 자리를 넓힌 곳이다."""

from pathlib import Path

import numpy as np

from horilab_msgs import Pose
from jenga_msgs import Look, SceneBlock, SceneState, Seen
from jenga_perception.far import tower_region
from jenga_perception.hold import Hold
from jenga_perception.module import FIRST_PAD, Held, Looker
from jenga_tower import TowerGeometry, load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
K = np.array([[650.0, 0.0, 640.0], [0.0, 650.0, 360.0], [0.0, 0.0, 1.0]])


def hold(t_ms: int = 5000) -> Hold:
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # 책상을 곧게 내려다본다
    T[:3, 3] = (0.17, 0.18, 0.40)
    image = np.full((720, 1280, 3), 120, np.uint8)
    depth = np.full((720, 1280), 0.40, np.float32)
    return Hold((image, image), (depth, depth), K, T, t_ms, ("a", "b"))


class FakeChanges:
    def __init__(self) -> None:
        self.asked: list[Look] = []

    def answer(self, q: Look) -> Seen:
        self.asked.append(q)
        return Seen(t_ms=7, still=True)


def looker(too_large: bool = False) -> tuple[Looker, list[tuple[str, int]], FakeChanges]:
    taken: list[tuple[str, int]] = []

    def take(tag: str, count: int) -> Held:
        taken.append((tag, count))
        return Held(hold(), too_large)

    changes = FakeChanges()
    return Looker(P, take, lambda image: [], changes, model="m@1"), taken, changes  # type: ignore[arg-type]


def test_a_far_look_takes_one_hold_and_segments_it() -> None:
    lk, taken, changes = looker()
    seen = lk.answer(Look(view="jenga/보기/둘레/01", what="whole"))
    assert taken == [("jenga/보기/둘레/01/whole", P.look.frames)]
    assert seen.t_ms == 5000 and seen.model == "m@1" and seen.frames == ["a", "b"]
    assert seen.blocks == [] and not changes.asked
    lk.answer(Look(view="v", what="tower", frames=9))
    assert taken[-1] == ("v/tower", 9)


def test_a_hold_whose_table_fix_is_too_large_gives_no_blocks() -> None:
    """책상 아닌 면을 잡았거나 팔이 다르게 섰다: 블록을 내지 않고 경고만 낸다 (다른 자리에서 다시 보기는 판단이 고른다)."""
    lk, _, _ = looker(too_large=True)
    seen = lk.answer(Look(view="v", what="whole"))
    assert seen.warnings == ["table_height"] and seen.blocks == []


def test_change_looks_go_to_the_change_reader() -> None:
    lk, taken, changes = looker()
    for what in ("before", "change", "twin"):
        assert lk.answer(Look(view="v", what=what)).t_ms == 7  # type: ignore[arg-type]
    assert [q.what for q in changes.asked] == ["before", "change", "twin"] and not taken


def test_without_a_scene_the_tower_region_is_wide_and_with_one_it_follows_the_blocks() -> None:
    """사람이 쌓은 탑은 설계 자리에서 벗어난다: 처음 보기는 값 파일 탑 자리를 넓혀 보고, 장면이 생기면 그 둘레를 본다."""
    lk, _, _ = looker()
    base = tower_region(TowerGeometry(P), P)
    wide = lk.region(Look(view="v", what="whole"))
    assert np.allclose(wide.lo[:2], base.lo[:2] - FIRST_PAD)
    assert np.allclose(wide.hi[:2], base.hi[:2] + FIRST_PAD)
    T = np.eye(4)
    T[:3, 3] = (0.300, 0.050, 0.009)
    scene = SceneState(
        t_ms=0,
        blocks=[
            SceneBlock(
                id=0,
                pose=Pose.from_matrix(T),
                sigma_mm=1.0,
                sigma_deg=1.0,
                shape="up",
                shape_from="pose",
                seen=1,
                last_seen_ms=0,
            )
        ],
    )
    near = lk.region(Look(view="v", what="whole", scene=scene))
    assert near.lo[0] < 0.300 < near.hi[0] and near.lo[1] < 0.050 < near.hi[1]
    assert near.hi[0] - near.lo[0] < 0.15
