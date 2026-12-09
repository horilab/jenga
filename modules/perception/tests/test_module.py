"""인식 모듈 (module.Perception): 시험 라우터에서 보라를 묻고, 노출 조작 → 가라앉은 창 → 버티기 → 책상 관측 → 셈을
거쳐 답이 오는지 가짜 세상(fake_world, 책상만 보이는 장)으로 본다. 모델 없이 셈한다."""

import dataclasses
import math
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import zenoh
from horibot_bus import bus
from modules.perception.tests.fake_world import FakeWorld

from horilab_msgs import Pose
from horilab_runtime import free_endpoint, keys, open_router, open_session
from jenga_msgs import Look, Seen
from jenga_perception.module import Perception
from jenga_perception.seer import Seer
from jenga_tower import load_params

P = load_params(Path(__file__).resolve().parents[3] / "params" / "jenga.toml")
APP = "jenga"


@pytest.fixture
def client() -> Iterator[zenoh.Session]:
    endpoint = free_endpoint()
    router = open_router(endpoint)
    try:
        with open_session(endpoint) as session:
            yield session
    finally:
        router.close()


class Host:
    """모듈 틀(`horilab_runtime.Module`)의 몫: 세션, 응용, 모듈 이름."""

    def __init__(self, session: zenoh.Session) -> None:
        self.session = session
        self.app = APP
        self.name = "perception"


def ask(session: zenoh.Session, look: Look) -> Seen | str:
    """보라를 묻는다: 답이나 오류 답의 글."""
    for reply in session.get(keys.perception(APP), payload=look.model_dump_json(), timeout=20):
        if reply.ok is not None:
            return Seen.model_validate_json(reply.ok.payload.to_bytes())
        assert reply.err is not None
        return reply.err.payload.to_string()
    raise AssertionError("인식 모듈이 답하지 않았다")


def block_at(x: float, y: float) -> Pose:
    T = np.eye(4)
    T[:3, 3] = [x, y, 0.009]
    return Pose.from_matrix(T)


def test_a_near_look_sets_its_exposure_waits_for_the_arm_and_answers(
    client: zenoh.Session,
) -> None:
    world = FakeWorld(client)
    observed: list[bus.ObservationMsg] = []
    sub = client.declare_subscriber(
        "calibration/wrist/observe",
        lambda s: observed.append(bus.ObservationMsg.model_validate_json(s.payload.to_bytes())),
    )
    try:
        time.sleep(0.3)
        with Perception(Host(client), Seer(P), P.look):
            time.sleep(0.5)  # 상태가 쌓여 가라앉은 창이 생긴다
            asked_ms = time.time() * 1000
            seen = ask(client, Look(view="가까운 보기", what="near", target=block_at(0.2, -0.1)))
            again = ask(client, Look(view="가까운 보기", what="near", target=block_at(0.2, -0.1)))
        assert isinstance(seen, Seen) and isinstance(again, Seen)
        # 책상만 보이는 장: 홈을 찾지 못하고 까닭이 온다
        assert seen.near is not None and not seen.near.found and seen.near.why
        near = P.look.near_exposure_us
        fixed = {"exposure": {"kind": "fixed", "exposure_us": near, "gain": P.look.gain}}
        assert world.controls == [fixed], "노출은 바뀔 때만 조작한다"
        first = world.asked[0]
        assert first["count"] == P.look.near_frames and first["streams"] == ["depth", "left"]
        assert first["exposure"] == {"kind": "value", "exposure_us": near, "gain": P.look.gain}
        assert first["tag"] == "perception-1-near"
        # 가라앉은 창의 시작 + 노출의 반 + 10 ms: 물은 때보다 앞이다 (그 창의 장을 버퍼에서 받는다)
        assert asked_ms - 1100 < first["after_ms"] < asked_ms
        deadline = time.monotonic() + 2
        while len(observed) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert [o.body.tag for o in observed] == ["perception-1-near", "perception-2-near"]
    finally:
        sub.undeclare()
        world.close()


def test_a_camera_fix_over_the_limit_gives_no_blocks(client: zenoh.Session) -> None:
    """팔이 카메라를 책상 위 0.27 m로 셈하는데 깊이의 책상은 0.25 m: 평면은 찾지만(±25 mm) 고칠 양 20 mm가 한계
    (12 mm) 밖이라 계획을 내지 않는다."""
    world = FakeWorld(client, arm_m=0.27)
    try:
        time.sleep(0.3)
        with Perception(Host(client), Seer(P), P.look):
            time.sleep(0.5)
            seen = ask(client, Look(view="jenga/집는 자리 보기", what="pick_area"))
        assert isinstance(seen, Seen) and seen.warnings == ["camera_fix"] and not seen.blocks
        far = P.look.far_exposure_us
        assert world.asked[0]["count"] == P.look.frames
        assert world.asked[0]["exposure"]["exposure_us"] == far
    finally:
        world.close()


def test_a_moving_arm_is_not_seen(client: zenoh.Session) -> None:
    """팔이 가라앉지 않으면 장을 묻지 않고 까닭을 오류 답으로 낸다."""
    world = FakeWorld(client)
    look = dataclasses.replace(P.look, settle_timeout=0.5)
    stop = False

    try:
        time.sleep(0.3)
        with Perception(Host(client), Seer(P), look):

            def wobble() -> None:
                k = 0
                while not stop:
                    k += 1
                    world.q_deg = [-30.0 + 0.5 * math.sin(k / 3), *world.q_deg[1:]]
                    time.sleep(0.01)

            mover = threading.Thread(target=wobble)
            mover.start()
            try:
                answer = ask(
                    client, Look(view="가까운 보기", what="near", target=block_at(0.2, -0.1))
                )
            finally:
                stop = True
                mover.join()
        assert isinstance(answer, str) and "SettleTimeout" in answer
        assert not world.asked
    finally:
        world.close()
