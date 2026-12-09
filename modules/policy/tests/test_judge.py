"""판단 v0: 기댄 블록부터, 뒤집힌 블록은 집지 않음, 실패 기억(같은 장면에서는 막고 바뀌면 연다), 다시 보기, 그만두기,
기록한 결정을 다시 내기."""

import math
from pathlib import Path

import numpy as np

from horilab_msgs import Pose
from horilab_policy import decide, load_spec, make_policy, replay, seeded
from jenga_msgs import NEAR_HIGH, Block, JudgeAnswer, JudgeRequest, Seen, Slot, Tried
from jenga_policy.judge import situation
from jenga_scene import Scene, fingerprint
from jenga_tower.params import load_params

ROOT = Path(__file__).resolve().parents[3]
JUDGE = make_policy(load_spec(ROOT / "params" / "policies" / "judge-0.toml"))
PARAMS = load_params(ROOT / "params" / "jenga.toml")
TOP = 0.01817
GOAL = Slot(layer=1, index=0)


def lying(x_mm: float, y_mm: float, yaw_deg: float = 0.0, flipped: bool = False) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if flipped:
        T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [x_mm / 1000, y_mm / 1000, TOP / 2]
    return T


def leaning_on(lower: np.ndarray) -> np.ndarray:
    """lower(길이가 x 쪽으로 누움)의 +y 위 모서리에 밑면이 걸친 15° 기운 블록."""
    th = math.radians(15.0)
    x_a = np.array([0.0, -math.cos(th), math.sin(th)])
    z_a = np.array([0.0, math.sin(th), math.cos(th)])
    edge = lower[:3, 3] + np.array([0.0, 0.0125, TOP / 2])
    T = np.eye(4)
    T[:3, :3] = np.stack([x_a, np.cross(z_a, x_a), z_a], 1)
    T[:3, 3] = edge - (TOP / math.sin(th) - 0.0375) * x_a + TOP / 2 * z_a
    return T


def scene_of(Ts: list[np.ndarray]) -> Scene:
    scene = Scene(PARAMS)
    scene.add_view(
        Seen(t_ms=1000, blocks=[Block(pose=Pose.from_matrix(T), confidence=0.9) for T in Ts])
    )
    return scene


def ask(
    scene: Scene, tried: list[Tried] | None = None, views: list[str] | None = None, seed: int = 0
) -> JudgeAnswer:
    state = scene.state()
    request = JudgeRequest(
        goal=GOAL,
        scene=state,
        tried=tried or [],
        pickable=[b.id for b in state.blocks],
        views=views or [],
    )
    answer, _ = decide(JUDGE, request, seeded(seed, "judge"), n=1)
    assert isinstance(answer, JudgeAnswer)
    return answer


def failed(scene: Scene, block: int, outcome: str = "missed") -> Tried:
    state = scene.state()
    sit = situation(next(b for b in state.blocks if b.id == block))
    return Tried(
        key=f"pick:{block}",
        fingerprint=fingerprint(state, block),
        situation=sit,
        ok=False,
        outcome=outcome,
        t_ms=2000,
    )


def test_the_leaning_block_is_picked_before_the_block_under_it() -> None:
    lower = lying(200, -150)
    scene = scene_of([lower, leaning_on(lower)])
    for seed in range(20):  # 성공 어림을 어떻게 뽑아도 받침을 먼저 빼지 않는다
        answer = ask(scene, seed=seed)
        assert answer.ranked[0].key == "pick:1", answer.ranked[0]
        under = next(c for c in answer.ranked if c.key == "pick:0")
        assert under.score < answer.ranked[0].score and "떨어질" in under.why


def test_a_flipped_block_is_not_picked_and_alone_it_cannot_be_done() -> None:
    scene = scene_of([lying(200, -150, flipped=True)])
    answer = ask(scene)
    assert answer.cannot and answer.ranked[0].kind == "hand_over"
    assert any("뒤집혀" in r for r in answer.reasons)
    pick = next(c for c in answer.ranked if c.key == "pick:0")
    assert pick.blocked


def test_a_failed_pick_is_not_repeated_in_the_same_scene_but_is_after_it_changes() -> None:
    scene = scene_of([lying(200, -150), lying(200, -60)])
    tried = [failed(scene, 0)]
    answer = ask(scene, tried)
    assert answer.ranked[0].key == "pick:1"
    assert next(c for c in answer.ranked if c.key == "pick:0").blocked
    moved = scene_of([lying(205, -150, 6.0), lying(200, -60)])  # 실패한 블록이 5 mm·6° 움직였다
    reopened = ask(moved, tried)
    assert not next(c for c in reopened.ranked if c.key == "pick:0").blocked


def test_after_a_block_was_not_found_a_new_view_comes_before_handing_over_and_only_once() -> None:
    scene = scene_of([lying(200, -150)])
    tried = [failed(scene, 0, outcome="not_found")]
    answer = ask(scene, tried, views=["jenga/보기/집는자리"])
    assert not answer.cannot and answer.ranked[0].kind == "view"
    looked = Tried(
        key="view:jenga/보기/집는자리",
        fingerprint=fingerprint(scene.state(), None),
        situation="",
        ok=True,
        outcome="seen",
        t_ms=3000,
    )
    again = ask(scene, [*tried, looked], views=["jenga/보기/집는자리"])
    assert again.cannot and again.ranked[0].kind == "hand_over"
    assert any("not_found" in r for r in again.reasons)


def test_a_recorded_decision_is_made_again_the_same() -> None:
    lower = lying(200, -150)
    scene = scene_of([lower, leaning_on(lower), lying(320, -150)])
    state = scene.state()
    request = JudgeRequest(goal=GOAL, scene=state, pickable=[b.id for b in state.blocks])
    answer, record = decide(JUDGE, request, seeded(3, "judge"), n=1)
    assert isinstance(answer, JudgeAnswer)
    assert replay(JUDGE, record) == answer
    for c in answer.ranked:
        assert 0.0 <= c.p <= 1.0 and 0.0 <= c.p_upper <= 1.0


def test_a_block_of_unknown_shape_is_looked_at_again_before_handing_over() -> None:
    T = lying(200, -150)
    T[2, 3] = 0.0141  # 누운 꼴인데 높이가 맞지 않아 꼴을 모른다
    scene = scene_of([T])
    answer = ask(scene, views=["jenga/보기/집는자리"])
    assert scene.state().blocks[0].shape == "unknown"
    assert not answer.cannot and answer.ranked[0].kind == "view"


def test_a_block_not_found_up_close_is_looked_at_from_higher_only_for_that_block() -> None:
    """블록마다의 보기 후보 (걸음 3): 가까운 보기가 홈을 못 찾아 막힌 블록에만 얻을 것이 있고, 그 블록 둘레 장면에서
    한 번만 본다."""
    scene = scene_of([lying(200, -150), lying(200, -60)])
    tried = [failed(scene, 0, outcome="groove_weak")]
    views = [f"{NEAR_HIGH}0", f"{NEAR_HIGH}1"]
    answer = ask(scene, tried, views=views)
    high = {c.view: c for c in answer.ranked if c.kind == "view"}
    assert not high[f"{NEAR_HIGH}0"].blocked and high[f"{NEAR_HIGH}0"].block == 0
    assert high[f"{NEAR_HIGH}1"].blocked, "집기가 막히지 않은 블록은 다시 볼 까닭이 없다"
    looked = Tried(
        key=f"view:{NEAR_HIGH}0",
        fingerprint=fingerprint(scene.state(), 0),
        situation="",
        ok=True,
        outcome="groove_weak",
        t_ms=3000,
    )
    again = ask(scene, [*tried, looked], views=views)
    assert next(c for c in again.ranked if c.view == f"{NEAR_HIGH}0").blocked


def test_a_pick_that_failed_for_lack_of_view_reopens_after_a_near_view_measured_the_block() -> None:
    """장면을 몰라서 난 실패 뒤에 더 위에서 본 가까운 보기가 블록을 쟀으면 같은 장면이어도 다시 집는다."""
    scene = scene_of([lying(200, -150)])
    tried = [failed(scene, 0, outcome="groove_weak")]
    assert next(c for c in ask(scene, tried).ranked if c.key == "pick:0").blocked
    scene.add_near(0, found=True, t_ms=4000, block_xy_mm=(200.3, -150.2), yaw_deg=0.4)
    assert not next(c for c in ask(scene, tried).ranked if c.key == "pick:0").blocked
