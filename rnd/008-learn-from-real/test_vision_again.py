"""실물 판의 먼 보기 장에 정답 그리기 (`vision_again.py`)의 시험.

가짜 판 폴더는 판 프로그램이 남기는 꼴 그대로 만든다: `moves.jsonl`의 보기·답·탑 놓기, 손목 카메라의 장 표와 깊이, 렌즈 값.
깊이는 진짜 카메라 자세로 그리고, 답(`Seen`)에는 조금 틀린 카메라 자세를 적는다 (실물의 팔 셈이 그렇다).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import vision_again as va

from jenga_learn.render import Block, Camera, label_lines, render

SIZE_MM = [75.0, 25.0, 18.0]
HALF = np.array(SIZE_MM) / 2000.0
SHAPE = (360, 480)
K = np.array([[450.0, 0.0, 240.0], [0.0, 450.0, 180.0], [0.0, 0.0, 1.0]])
MODE = "480x360@5+ir"
SCALE = 0.0001
REAL = Path(__file__).resolve().parents[5] / "records/games/2026-12-23_21-13-38_real-push-tower"


def quat_of(R: np.ndarray) -> list[float]:
    w = float(np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2)
    x = float((R[2, 1] - R[1, 2]) / (4 * w))
    y = float((R[0, 2] - R[2, 0]) / (4 * w))
    z = float((R[1, 0] - R[0, 1]) / (4 * w))
    return [x, y, z, w]


def pose_of(T: np.ndarray) -> dict[str, Any]:
    return {"xyz_mm": [float(v) * 1000 for v in T[:3, 3]], "quat_xyzw": quat_of(T[:3, :3])}


def tower(layers: int = 5) -> dict[str, np.ndarray]:
    """블록 이름 → 자세 (4 × 4, m). 홀수 층은 x로 길고 짝수 층은 y로 길다."""
    turned = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out: dict[str, np.ndarray] = {}
    for layer in range(1, layers + 1):
        for i in (-1, 0, 1):
            T = np.eye(4)
            T[2, 3] = (layer - 0.5) * 0.018
            if layer % 2:
                T[:2, 3] = [0.30, 0.025 * i]
            else:
                T[:3, :3] = turned
                T[:2, 3] = [0.30 + 0.025 * i, 0.0]
            out[f"jenga/탑/{layer:02d}/{i:+d}"] = T
    return out


def looking(eye: tuple[float, float, float], at: tuple[float, float, float]) -> np.ndarray:
    """eye에서 at을 보는 카메라 자세 (카메라 → 셀): 카메라 z가 보는 쪽, y가 아래."""
    forward = np.array(at) - np.array(eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    T[:3, 3] = eye
    return T


def nudged(
    T: np.ndarray, mm: tuple[float, float, float], deg: tuple[float, float, float]
) -> np.ndarray:
    """조금 틀린 카메라 자세: 탑 가운데 둘레로 돌리고 옮긴다."""
    return va.moved_camera(
        Camera(T, K),
        np.array([0.30, 0.0, 0.045]),
        np.array([*np.array(mm) / 1000, *np.radians(deg)]),
    ).pose


def boxes_of(twin: dict[str, np.ndarray]) -> dict[str, Any]:
    return {name: {"pose": pose_of(T), "size_mm": SIZE_MM} for name, T in twin.items()}


def blocks_of(twin: dict[str, np.ndarray]) -> list[Block]:
    return [Block(T[:3, 3], T[:3, :3]) for T in twin.values()]


TRUE = looking((0.12, -0.16, 0.30), (0.30, 0.0, 0.05))
WRONG = nudged(TRUE, (3.0, -2.0, 4.0), (0.8, -0.6, 1.0))


def write_game(folder: Path, looks: list[dict[str, Any]]) -> Path:
    """가짜 판 폴더. looks의 항목: twin(그때의 탑), said(답에 적힌 카메라 자세), 그리고 고를 수 있는 것들.

    after=False면 탑 놓기가 보기 앞에 있다. moved=True면 보기와 탑 놓기 사이에 블록을 움직이는 물음이 있다. fake=True면 답에
    카메라가 없다 (가짜 인식). what은 보기의 종류다. true는 깊이를 그릴 진짜 카메라 자세다 (안 주면 `TRUE`)."""
    wrist = folder / "camera/wrist"
    wrist.mkdir(parents=True)
    (folder / "calibration").mkdir()
    (wrist / "meta.json").write_text(json.dumps({"depth_scale": SCALE}), encoding="utf-8")
    lens = {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]}
    (folder / "calibration/wrist-1.json").write_text(
        json.dumps({"lenses": [{"mode": MODE, "stream": "depth", "lens": lens}]}), encoding="utf-8"
    )
    moves: list[dict[str, Any]] = []
    rows = ["captured,frame,color,depth,infrared,mode,exposure_us,tag"]
    t, n = 1000.0, 0

    def say(kind: str, phase: str, body: dict[str, Any]) -> None:
        nonlocal t
        t += 200.0
        moves.append({"n": n, "phase": phase, "type": kind, "body": body, "t": t})

    for number, look in enumerate(looks):
        twin = look["twin"]
        scene = {"group": va.TOWER, "boxes": boxes_of(twin)}
        if not look.get("after", True):
            n += 1
            say("SceneSet", "ask", scene)
            say("SceneSet", "reply", {})
        n += 1
        asked = n
        view = look.get("view", "jenga/보기/둘레/03")
        say("Look", "ask", {"view": view, "what": look.get("what", "whole")})
        frames = [number * 10 + k for k in range(1, 6)]
        standing = {k: v for k, v in twin.items() if va.FALLEN not in k}
        depth = render(blocks_of(standing), HALF, Camera(look.get("true", TRUE), K), SHAPE).depth
        assert depth is not None
        raw = np.where(np.isfinite(depth), depth / SCALE, 0).astype(np.uint16)
        for frame in frames:
            cv2.imwrite(str(wrist / f"d{frame}.png"), raw)
            cv2.imwrite(str(wrist / f"i{frame}.png"), np.full((*SHAPE, 3), 90, np.uint8))
            rows.append(
                f"{t / 1000:.3f},{frame},,d{frame}.png,i{frame}.png,{MODE},45848,{view}/whole"
            )
        body: dict[str, Any] = {"blocks": [{}, {}], "model": "seg@abc", "quality": {"washed": 0.5}}
        if not look.get("fake"):
            body |= {"camera": pose_of(look.get("said", TRUE)), "frames": frames}
        n = asked
        say("Seen", "reply", body)
        if look.get("moved"):
            n += 100
            say("GuardedLine", "ask", {})
        if look.get("after", True):
            n += 100
            say("SceneSet", "ask", scene)
            say("SceneSet", "reply", {})
        n += 100
        say("Line", "ask", {})
    (folder / "moves.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in moves), encoding="utf-8"
    )
    (wrist / "frames.csv").write_text("\n".join(rows), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """보기 셋인 판 하나의 정답 묶음: 틀린 카메라 자세가 적힌 온전한 탑, 블록 하나가 떨어진 뒤, 가짜 인식의 답."""
    root = tmp_path_factory.mktemp("vision")
    fallen = tower() | {"jenga/탑/떨어진/0": np.eye(4)}
    game = write_game(
        root / "2026-12-25_09-10-11_real-a",
        [
            {"twin": tower(), "said": WRONG},
            {"twin": fallen, "said": TRUE, "view": "jenga/보기/둘레/04"},
            {"twin": tower(), "fake": True, "view": "jenga/보기/위/14"},
        ],
    )
    out = root / "labels" / game.name
    return out, va.label_game(game, out)


def truth() -> list[tuple[int, np.ndarray]]:
    """진짜 카메라 자세로 그린 정답 면들 (자르지 않은 장의 마스크)."""
    drawn = render(blocks_of(tower()), HALF, Camera(TRUE, K), SHAPE)
    return va.face_masks(label_lines(drawn, (0, 0, SHAPE[1], SHAPE[0])), SHAPE[1], SHAPE[0])


def test_a_pose_is_read_as_a_matrix() -> None:
    T = nudged(TRUE, (5.0, 0.0, -3.0), (2.0, 1.0, -3.0))
    assert np.allclose(va.matrix_of(pose_of(T)), T, atol=1e-9)


def test_names_for_files_are_plain() -> None:
    assert va.view_code("jenga/보기/둘레/03") == "around03"
    assert va.view_code("jenga/보기/위/14") == "top14"
    assert va.short("2026-12-23_20-48-22_real-push-tower") == "1223-2048"
    assert va.short("other") == "other"


def test_the_twin_is_the_tower_measured_right_after_the_look(tmp_path: Path) -> None:
    """보기 뒤에 다시 잰 탑을 쓴다. 길을 셈하려고 블록 하나를 뺀 장면이 뒤따라도 블록이 가장 많은 것을 고른다."""
    game = write_game(tmp_path / "g", [{"twin": tower()}])
    moves = [json.loads(s) for s in (game / "moves.jsonl").read_text(encoding="utf-8").splitlines()]
    asked = next(i for i, m in enumerate(moves) if m["type"] == "Look")
    answered = next(i for i, m in enumerate(moves) if m["type"] == "Seen")
    full = moves[answered + 1]
    assert full["type"] == "SceneSet"
    fewer = json.loads(json.dumps(full))
    fewer["body"]["boxes"].pop("jenga/탑/03/+0")
    fewer["t"] = full["t"] + 500.0
    late = json.loads(json.dumps(fewer))
    late["body"]["boxes"] = {}
    late["t"] = full["t"] + va.BURST_MS + 1.0
    found = va.twin_for(
        [*moves[: answered + 2], fewer, late, *moves[answered + 2 :]], asked, answered
    )
    assert found is not None
    assert found[1] == "after"
    assert len(found[0]) == 15


@pytest.mark.parametrize(
    ("look", "where"),
    [
        ({"after": False}, "before"),
        ({"moved": True}, None),
        ({}, "after"),
    ],
)
def test_a_twin_across_a_move_is_not_used(
    tmp_path: Path, look: dict[str, Any], where: str | None
) -> None:
    """보기와 탑 놓기 사이에 블록을 움직이는 물음이 있으면 그 탑은 그 장의 탑이 아니다. 뒤에 없으면 앞의 것을 쓴다."""
    game = write_game(tmp_path / "g", [{"twin": tower(), **look}])
    looks, left = va.looks_of(game)
    if where is None:
        assert not looks
        assert "트윈" in left[0]
    else:
        assert [one.twin for one in looks] == [where]
        assert len(looks[0].boxes) == 15


def test_only_whole_looks_with_a_camera_are_read(tmp_path: Path) -> None:
    game = write_game(
        tmp_path / "g",
        [
            {"twin": tower(), "said": WRONG},
            {"twin": tower(), "what": "block"},
            {"twin": tower(), "fake": True},
        ],
    )
    looks, left = va.looks_of(game)
    assert len(looks) == 1
    assert looks[0].frame == 3
    assert looks[0].seen == 2
    assert looks[0].model == "seg@abc"
    assert np.allclose(looks[0].camera, WRONG, atol=1e-6)
    assert len(left) == 1
    assert "가짜 인식" in left[0]


def test_a_wrong_camera_pose_is_settled_on_the_depth() -> None:
    """답에 적힌 카메라 자세가 3 mm, 1도쯤 틀려도 그 장의 깊이에 맞춰 고쳐, 그린 탑이 깊이와 다시 겹친다."""
    blocks = blocks_of(tower())
    depth = render(blocks, HALF, Camera(TRUE, K), SHAPE).depth
    assert depth is not None
    depth = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
    lo, hi = np.array([0.2625, -0.0375, 0.0]), np.array([0.3375, 0.0375, 0.09])
    before = va.agreement(blocks, HALF, Camera(WRONG, K), depth, lo, hi)
    camera, moved, edge = va.settle(blocks, HALF, Camera(WRONG, K), depth, lo, hi)
    after = va.agreement(blocks, HALF, camera, depth, lo, hi)
    assert before[0] < 0.6
    assert after[0] > 0.85
    assert not edge
    assert np.abs(moved[:3]).max() < 0.012
    there = va.settle(blocks, HALF, Camera(TRUE, K), depth, lo, hi)
    assert np.abs(there[1]).max() < 1e-9, "맞는 자세는 움직이지 않는다"


def test_a_pose_too_far_off_is_not_used() -> None:
    blocks = blocks_of(tower())
    depth = render(blocks, HALF, Camera(TRUE, K), SHAPE).depth
    assert depth is not None
    depth = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
    lo, hi = np.array([0.2625, -0.0375, 0.0]), np.array([0.3375, 0.0375, 0.09])
    far = nudged(TRUE, (0.0, 0.0, 30.0), (0.0, 0.0, 0.0))
    assert va.settle(blocks, HALF, Camera(far, K), depth, lo, hi)[2]


def test_a_look_that_shows_only_top_faces_is_left_out(tmp_path: Path) -> None:
    """위에서 내려다봐 옆을 향한 면이 안 보이는 장은 깊이로 탑의 돌림을 잡지 못해 쓰지 않는다. 겹친 그림은 남긴다."""
    above = looking((0.30, -0.01, 0.42), (0.30, 0.0, 0.05))
    game = write_game(
        tmp_path / "2026-12-25_09-10-11_real-a", [{"twin": tower(), "said": above, "true": above}]
    )
    out = tmp_path / "out"
    summary = va.label_game(game, out)
    assert summary["images"] == 0
    assert any("옆을 향한 면" in line for line in summary["left"])
    assert len(list((out / "checks").glob("left-*.jpg"))) == 1
    assert not list((out / "images").iterdir())
    assert va.sideways(["2 0.1 0.1 0.2 0.1 0.2 0.2", "0 0.1 0.1 0.2 0.1 0.2 0.2"])
    assert not va.sideways(["2 0.1 0.1 0.2 0.1 0.2 0.2", ""])


def test_a_look_that_does_not_meet_the_depth_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """고친 뒤에도 그린 면과 잰 깊이가 맞은 몫이 문턱보다 낮은 장은 쓰지 않는다 (여기서는 문턱을 올려서 본다)."""
    monkeypatch.setattr(va, "MATCH_LEAST", 1.01)
    game = write_game(tmp_path / "2026-12-25_09-10-11_real-a", [{"twin": tower(), "said": TRUE}])
    out = tmp_path / "out"
    summary = va.label_game(game, out)
    assert summary["images"] == 0
    assert any("맞은 몫" in line for line in summary["left"])
    assert len(list((out / "checks").glob("left-*.jpg"))) == 1
    # 다시 그리면 앞 것의 장이 남지 않는다
    monkeypatch.setattr(va, "MATCH_LEAST", 0.5)
    assert va.label_game(game, out)["images"] == 1
    assert not list((out / "checks").glob("left-*.jpg"))
    assert len(list((out / "images").iterdir())) == 1


def test_labels_are_drawn_where_the_blocks_are(bundle: tuple[Path, dict[str, Any]]) -> None:
    """틀린 카메라 자세가 적힌 장에도, 정답 면은 진짜 블록 면 자리에 그려진다."""
    out, summary = bundle
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert index["classes"] == ["end", "side", "top"]
    assert summary["images"] == 1
    item = index["images"][0]
    assert item["name"] == "g1225-0910_around03_000003"
    assert item["group"] == "g1225-0910"
    assert item["seen"] == 2
    assert item["agree"] > 0.85
    assert {"fit", "image_sha256", "label_sha256", "view", "run"} <= set(item)
    lines = (out / "labels" / f"{item['name']}.txt").read_text(encoding="utf-8").splitlines()
    assert (out / "images" / f"{item['name']}.png").exists()
    assert (out / "checks" / f"{item['name']}.jpg").exists()
    assert item["faces"] == len(lines)
    x0, y0, x1, y1 = item["crop"]
    got = va.face_masks(lines, x1 - x0, y1 - y0)
    want = truth()
    assert sorted(cls for cls, _ in got) == sorted(cls for cls, _ in want)
    for cls, mask in got:
        full = np.zeros(SHAPE, bool)
        full[y0:y1, x0:x1] = mask
        # 작은 가짜 장의 끝면은 21 × 15화소라 한 화소 어긋나면 0.8이다
        assert max(va.overlap(full, m) for c, m in want if c == cls) > 0.7
    # 고치지 않고 적힌 자세 그대로 그렸다면 어긋났을 장이다
    wrong = render(blocks_of(tower()), HALF, Camera(WRONG, K), SHAPE)
    off = va.face_masks(label_lines(wrong, (0, 0, SHAPE[1], SHAPE[0])), SHAPE[1], SHAPE[0])
    assert min(max(va.overlap(m, w) for c, w in want if c == cls) for cls, m in off) < 0.6


def test_looks_after_blocks_fell_are_left_out(bundle: tuple[Path, dict[str, Any]]) -> None:
    """트윈에 떨어진 블록이 있던 때의 장과 가짜 인식의 답은 정답에 넣지 않고 까닭을 적는다."""
    _, summary = bundle
    assert len(summary["left"]) == 2
    assert any("떨어진 블록 1개" in line and "둘레/04" in line for line in summary["left"])
    assert any("가짜 인식" in line for line in summary["left"])


def test_found_faces_are_counted_by_overlap() -> None:
    def square(x: int, y: int, size: int = 20) -> np.ndarray:
        mask = np.zeros((100, 100), bool)
        mask[y : y + size, x : x + size] = True
        return mask

    truth_faces = [(0, square(0, 0)), (0, square(40, 0)), (1, square(0, 40)), (2, square(40, 40))]
    found = [
        (0, square(2, 0)),  # 같은 부류, 조금 어긋남: 찾음
        (1, square(40, 0)),  # 자리는 맞는데 부류가 다름
        (1, square(0, 52)),  # 반도 안 겹침: 못 찾음
        (2, square(70, 70)),  # 정답에 없는 조각
    ]
    met = va.meet(truth_faces, found)
    assert met["faces"] == {"end": [2, 1], "side": [1, 0], "top": [1, 0]}
    assert met["hits"] == [1, 0, 0, 0]
    assert met["any_class"] == 2
    assert met["found"] == 4
    assert met["alone"] == 2
    total = va.total_of([met, met])
    assert total["truth"] == 8
    assert total["hit"] == 2
    assert total["share"] == 0.25
    # 다른 모델이 같은 장에서 뒤의 셋을 찾았다면: 한쪽만 찾은 면은 1과 3이다
    better = va.meet(truth_faces, [(0, square(40, 0)), (1, square(0, 40)), (2, square(40, 40))])
    assert better["hits"] == [0, 1, 1, 1]
    only_a, only_b, p = va.paired({"a": met}, {"a": better, "b": better})
    assert (only_a, only_b) == (1, 3)
    assert 0.5 < p <= 1.0


def test_a_model_is_scored_on_the_labels(bundle: tuple[Path, dict[str, Any]]) -> None:
    """정답 묶음의 장마다 모델을 돌려 견준다: 끝면만 찾는 가짜 모델은 끝면 수만큼 찾는다."""
    out, _ = bundle
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    name = index["images"][0]["name"]
    lines = (out / "labels" / f"{name}.txt").read_text(encoding="utf-8").splitlines()

    def ends_only(image: np.ndarray) -> list[tuple[int, np.ndarray]]:
        h, w = image.shape[:2]
        return [(cls, mask) for cls, mask in va.face_masks(lines, w, h) if cls == 0]

    done = va.score_bundle(out, ends_only)
    ends = sum(line.startswith("0 ") for line in lines)
    assert ends > 0
    assert done["total"]["faces"]["end"] == [ends, ends]
    assert done["total"]["hit"] == ends
    assert done["total"]["truth"] == len(lines)
    assert done["total"]["alone"] == 0
    assert done["seen"] == 2
    assert done["blocks"] == index["images"][0]["blocks"]
    assert "정답 면" in va.told(out.name, "seg@abc", done)


class FakeNas:
    """NAS 구실: 사진 판의 데이터셋 판 하나를 읽어 주고, 올린 폴더를 적어 둔다."""

    def __init__(self) -> None:
        self.up: list[str] = []

    def read_text(self, rel: str) -> str:
        assert rel == va.BASE_DATASET
        return json.dumps(
            {
                "labels": "jenga/datasets/labels/photo",
                "min_fit": 0.72,
                "hold_out": ["s02"],
                "train": [{"name": "a", "labels": "jenga/datasets/labels/r1"}],
                "val": [{"name": "b"}],
            }
        )

    def copy_up(self, local: Path, rel: str) -> None:
        self.up.append(rel)


def fake_bundle(folder: Path, images: int) -> None:
    folder.mkdir(parents=True)
    group = f"g{va.short(folder.name)}"
    index = {
        "classes": ["end", "side", "top"],
        "images": [{"name": f"{group}_{k}", "group": group} for k in range(images)],
    }
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """NAS, 데이터셋 단계, 일 넣기를 가짜로 바꾼다. 부른 것을 적어 둔 것을 돌려준다."""
    seen: dict[str, Any] = {"nas": FakeNas(), "datasets": [], "queued": []}

    def dataset_step(args: dict[str, Any], ctx: Any) -> dict[str, Any]:
        seen["datasets"].append(args)
        mark = f"{len(args['labels']):02d}{len(args['hold_out']):02d}" + "0" * 20
        return {
            "dataset": f"{args['name']}/{mark[:12]}.json",
            "fingerprint": mark,
            "train": 9,
            "val": 2,
        }

    class Done:
        returncode = 0
        stdout = "넣었다: 7\n"
        stderr = ""

    def run(command: list[str], **_: Any) -> Done:
        seen["queued"].append(command)
        return Done()

    monkeypatch.setattr("horilab_archive.nas.Nas.from_settings", lambda _: seen["nas"])
    monkeypatch.setattr("horilab_archive.settings.Settings.load", lambda: None)
    monkeypatch.setattr("horilab_pipeline.learn_steps.dataset_step", dataset_step)
    monkeypatch.setattr(va.subprocess, "run", run)
    return seen


def train_args(bundles: Path, **more: Any) -> Any:
    import argparse

    return argparse.Namespace(
        **({"bundles": bundles, "hold": None, "test": None, "dry": False, "again": False} | more)
    )


def test_retraining_is_queued_once_per_new_labels(tmp_path: Path, pipeline: dict[str, Any]) -> None:
    """실물 판의 정답을 사진 판의 정답에 더해 일을 넣는다. 나눔은 적어 두어 다음에는 인자 없이 치고, 더한 장이 없으면 안 넣는다."""
    names = [
        "2026-12-13_02-47-05_real-a",
        "2026-12-13_06-54-44_real-b",
        "2026-12-23_21-13-38_real-c",
    ]
    for name in names:
        fake_bundle(tmp_path / name, 3)
    fake_bundle(tmp_path / "2026-12-12_01-01-01_real-none", 0)  # 장이 없는 묶음은 넣지 않는다
    va.train(train_args(tmp_path, hold=[names[1]], test=[names[2]]))
    made = pipeline["datasets"][0]
    assert made["labels"] == [
        "jenga/datasets/labels/photo",
        "jenga/datasets/labels/r1",
        f"{va.NAS_LABELS}/{names[0]}",
        f"{va.NAS_LABELS}/{names[1]}",
    ]
    assert made["hold_out"] == ["s02", "g1213-0654"]
    assert made["name"].endswith(va.EXPERIMENT), (
        "pull-model은 실험 이름의 폴더에 든 데이터셋 판의 실행만 받는다"
    )
    assert pipeline["nas"].up == [f"{va.NAS_LABELS}/{n}" for n in names[:2]]
    job = json.loads(pipeline["queued"][0][-1])
    assert job["experiment"] == va.EXPERIMENT
    assert (
        job["dataset"]
        == json.loads((tmp_path / "train.json").read_text(encoding="utf-8"))["dataset"]
    )
    # 인자 없이 다시: 같은 나눔이고 더한 장이 없어 일을 넣지 않는다
    va.train(train_args(tmp_path))
    assert len(pipeline["queued"]) == 1
    # 새 판의 정답이 들어오면: 적어 둔 나눔 그대로 그 판만 더해 넣는다
    fake_bundle(tmp_path / "2026-12-25_14-00-00_real-d", 2)
    va.train(train_args(tmp_path))
    assert len(pipeline["queued"]) == 2
    assert pipeline["datasets"][-1]["labels"][-1].endswith("2026-12-25_14-00-00_real-d")
    assert f"{va.NAS_LABELS}/{names[2]}" not in pipeline["datasets"][-1]["labels"]
    assert pipeline["datasets"][-1]["hold_out"] == ["s02", "g1213-0654"]


def test_a_dry_run_uploads_and_queues_nothing(tmp_path: Path, pipeline: dict[str, Any]) -> None:
    fake_bundle(tmp_path / "2026-12-13_02-47-05_real-a", 3)
    va.train(train_args(tmp_path, hold=[], test=[], dry=True))
    assert not pipeline["nas"].up
    assert not pipeline["datasets"]
    assert not pipeline["queued"]
    assert not (tmp_path / "split.json").exists()
    with pytest.raises(SystemExit):  # 빼 두려는 판의 정답이 없으면 멈춘다
        va.train(train_args(tmp_path, hold=["2026-12-14_00-00-00_real-x"], test=[], dry=True))


def test_a_retrained_model_becomes_the_candidate_only_if_it_finds_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """받은 모델을 가르칠 때 넣지 않은 판의 장에서 판에 쓰는 모델과 견줘, 더 많이 찾았을 때만 후보로 적는다."""
    import argparse

    test_game = "2026-12-23_21-13-38_real-c"
    fake_bundle(tmp_path / test_game, 2)
    record = {
        "dataset": "jenga/datasets/far-view-games/abc.json",
        "fingerprint": "abc" * 8,
        "test": [test_game],
    }
    (tmp_path / "train.json").write_text(json.dumps(record), encoding="utf-8")
    pulled = {"dataset": "jenga/datasets/far-view-games/other.json"}

    class Done:
        returncode = 0
        stdout = stderr = ""

    def run(command: list[str], **_: Any) -> Done:
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "spec.json").write_text(
            json.dumps({"source": {"mlflow_run": "r1", **pulled}}), encoding="utf-8"
        )
        return Done()

    hits = {"base": [1, 0, 0, 1], "new": [1, 1, 1, 0]}

    def compare(bundles: Any, models: Any, params: Any) -> list[tuple[str, dict[str, Any]]]:
        def met(found: list[int]) -> dict[str, Any]:
            return {
                "faces": {"end": [4, sum(found)], "side": [0, 0], "top": [0, 0]},
                "hits": found,
                "any_class": 0,
                "found": 4,
                "alone": 0,
            }

        return [("seg@base", {"g/a": met(hits["base"])}), ("seg@new", {"g/a": met(hits["new"])})]

    monkeypatch.setattr(va.subprocess, "run", run)
    monkeypatch.setattr(va, "compare", compare)
    a = argparse.Namespace(bundles=tmp_path, base=tmp_path / "base", params=tmp_path, again=False)
    with pytest.raises(SystemExit):  # 받은 모델이 이번 일의 것이 아니다 (아직 안 끝났다)
        va.take(a)
    assert not (tmp_path / "take.json").exists()
    pulled["dataset"] = record["dataset"]
    va.take(a)
    taken = json.loads((tmp_path / "take.json").read_text(encoding="utf-8"))
    assert (taken["only_base"], taken["only_new"]) == (1, 2)
    assert (taken["hit_base"], taken["hit_new"], taken["faces"]) == (2, 3, 4)
    assert taken["candidate"] is True
    assert Path((tmp_path / "candidate.txt").read_text(encoding="utf-8")).name == "abcabcabcabc"
    # 더 찾지 못한 모델은 후보로 적지 않는다 (앞의 후보는 그대로 둔다)
    (tmp_path / "candidate.txt").unlink()
    hits["new"] = [1, 0, 0, 0]
    va.take(a)  # 이미 받아 견준 모델은 다시 하지 않는다
    assert not (tmp_path / "candidate.txt").exists()
    a.again = True
    va.take(a)
    assert json.loads((tmp_path / "take.json").read_text(encoding="utf-8"))["candidate"] is False
    assert not (tmp_path / "candidate.txt").exists()


def fake_model(folder: Path, body: bytes, experiment: str = "far-view") -> str:
    """모델 폴더 (가중치와 명세). 가중치의 지문을 돌려준다."""
    import hashlib

    folder.mkdir(parents=True)
    (folder / "w.pth").write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    spec = {
        "name": "rfdetr-seg-medium",
        "file": "w.pth",
        "sha256": sha,
        "classes": ["end", "side", "top"],
        "resolution": 576,
        "source": {"experiment": experiment},
    }
    (folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    return sha


def use_args(bundles: Path, live: Path, model: Path | None = None, back: bool = False) -> Any:
    import argparse

    return argparse.Namespace(bundles=bundles, live=live, model=model, back=back)


def test_the_model_for_games_is_swapped_and_the_old_one_is_kept(tmp_path: Path) -> None:
    """판에 쓰는 모델을 후보로 바꾸면 앞의 것이 옆에 남고, 되돌리면 그대로 돌아온다."""
    from horilab_vision.spec import checked_weights

    live, bundles = tmp_path / "models/far-view", tmp_path / "bundles"
    old = fake_model(live, b"old")
    new = fake_model(bundles / "models/abc", b"new", "far-view-games")
    (bundles / "candidate.txt").write_text((bundles / "models/abc").as_posix(), encoding="utf-8")
    va.use(use_args(bundles, live))  # 모델을 안 주면 후보를 쓴다
    assert checked_weights(live)[0].sha256 == new
    kept = tmp_path / f"models/far-view-{old[:12]}"
    assert checked_weights(kept)[0].sha256 == old
    assert Path((bundles / "previous.txt").read_text(encoding="utf-8")) == kept
    assert not (bundles / "candidate.txt").exists()  # 후보가 판에 쓰는 모델이 됐다
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == [live.name, kept.name]
    used = json.loads((bundles / "used.json").read_text(encoding="utf-8"))
    assert [(u["from"][-12:], u["to"][-12:]) for u in used] == [(old[:12], new[:12])]
    assert used[0]["experiment"] == "far-view-games"  # 어느 실험의 모델인지 (명세의 source)
    # 같은 모델을 또 쓰라고 하면 아무것도 바꾸지 않는다
    va.use(use_args(bundles, live, model=bundles / "models/abc"))
    assert Path((bundles / "previous.txt").read_text(encoding="utf-8")) == kept
    assert len(json.loads((bundles / "used.json").read_text(encoding="utf-8"))) == 1
    # 되돌리기: 앞의 것이 돌아오고, 방금 쓰던 것이 앞의 것이 된다
    va.use(use_args(bundles, live, back=True))
    assert checked_weights(live)[0].sha256 == old
    after = Path((bundles / "previous.txt").read_text(encoding="utf-8"))
    assert after == tmp_path / f"models/far-view-{new[:12]}"
    assert checked_weights(after)[0].sha256 == new


def test_a_model_that_cannot_be_read_is_not_put_in(tmp_path: Path) -> None:
    from horilab_vision.spec import checked_weights

    live, bundles = tmp_path / "models/far-view", tmp_path / "bundles"
    old = fake_model(live, b"old")
    fake_model(bundles / "models/bad", b"new")
    (bundles / "models/bad/w.pth").write_bytes(b"other")  # 가중치의 지문이 명세와 다르다
    with pytest.raises(SystemExit):
        va.use(use_args(bundles, live, model=bundles / "models/bad"))
    with pytest.raises(SystemExit):  # 후보도 없고 모델도 안 줬다
        va.use(use_args(bundles, live))
    with pytest.raises(SystemExit):  # 되돌릴 것이 없다
        va.use(use_args(bundles, live, back=True))
    assert checked_weights(live)[0].sha256 == old
    assert not (bundles / "previous.txt").exists()
    assert [p.name for p in (tmp_path / "models").iterdir()] == [live.name]


def test_vision_is_done_only_after_a_game_with_the_retrained_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """요구 목록의 인식 줄: 정답, 받아 견준 기록, 더 찾은 것에 더해, 다시 가르친 모델을 판에 넣고 둔 실물 판이 있어야 됨이다."""
    import asks

    monkeypatch.setattr(asks, "B", tmp_path)
    folder = tmp_path / "vision-real"

    def game(name: str, model: str) -> None:
        (folder / name).mkdir(parents=True)
        body = {"images": [{"model": model}], "summary": {"images": 1, "faces": 20}}
        (folder / name / "index.json").write_text(json.dumps(body), encoding="utf-8")

    game("2026-12-23_21-13-38_real-a", "seg@old")
    assert asks.vision()[0] is False
    taken = {"mlflow_run": "r" * 32, "tests": ["a"], "images": 2, "faces": 56, "dataset": "d"}
    taken |= {
        "hit_base": 24,
        "hit_new": 48,
        "only_base": 0,
        "only_new": 24,
        "p": 0.0,
        "new": "seg@new",
    }
    (folder / "take.json").write_text(json.dumps(taken), encoding="utf-8")
    done, text = asks.vision()
    assert (
        done is False and "다시 가르친 모델로 둔 실물 판 0" in text
    )  # 더 찾았어도 판에서 쓴 적이 없다
    used = [{"at": "t", "from": "seg@old", "to": "seg@new", "experiment": "far-view-games"}]
    (folder / "used.json").write_text(json.dumps(used), encoding="utf-8")
    assert asks.vision()[0] is False  # 판에 넣기만 했다
    game("2026-12-25_15-00-00_real-b", "seg@new")
    done, text = asks.vision()
    assert done is True and "다시 가르친 모델로 둔 실물 판 1" in text
    # 사진 판만으로 가르친 모델을 넣고 둔 판은 세지 않는다
    used[0]["experiment"] = "far-view"
    (folder / "used.json").write_text(json.dumps(used), encoding="utf-8")
    assert asks.vision()[0] is False


def test_vision_counts_the_model_in_use_on_the_games_after_it_was_put_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """12-27: 판에 넣은 모델을 또 다시 가르친 후보와 견준 기록이 `take.json`을 덮어, 실물 장으로 가르친 덕에 14 → 59개를 찾게 된 것이
    목록에서 "안 됨"이 됐다. 넣은 뒤에 둔 실물 판의 장(가르칠 때 없던 것)에서 넣기 전 모델과 견준 것도 본다."""
    import asks

    monkeypatch.setattr(asks, "B", tmp_path)
    folder = tmp_path / "vision-real"

    def game(name: str, model: str, old: list[int], new: list[int]) -> None:
        (folder / name).mkdir(parents=True)
        body = {"images": [{"model": model}], "summary": {"images": 1, "faces": len(old)}}
        (folder / name / "index.json").write_text(json.dumps(body), encoding="utf-8")
        for sha, hits in (("aaa", old), ("bbb", new)):
            met = {"images": {"one": {"hits": hits}}}
            (folder / name / f"score-{sha}.json").write_text(json.dumps(met), encoding="utf-8")

    taken = {"mlflow_run": "r" * 32, "tests": ["a"], "images": 2, "faces": 56, "dataset": "d"}
    taken |= {"hit_base": 48, "hit_new": 49, "only_base": 1, "only_new": 2, "p": 1.0}
    used = [
        {
            "at": "2026-12-25 13:37:54",
            "from": "seg@aaa",
            "to": "seg@bbb",
            "experiment": "far-view-games",
        }
    ]
    # 넣기 전의 판은 가르칠 때 쓴 장일 수 있어 세지 않는다
    game("2026-12-23_21-13-38_real-a", "seg@aaa", [0] * 20, [1] * 20)
    (folder / "take.json").write_text(json.dumps(taken), encoding="utf-8")
    (folder / "used.json").write_text(json.dumps(used), encoding="utf-8")
    assert asks.since_used(folder, used) == {}
    assert asks.vision()[0] is False
    # 넣은 뒤의 판에서 거의 같으면 됨이 아니다
    game("2026-12-27_15-47-36_real-b", "seg@bbb", [1] * 9 + [0], [1] * 10)
    assert asks.vision()[0] is False
    game("2026-12-27_22-48-10_real-c", "seg@bbb", [1] * 5 + [0] * 15, [1] * 18 + [0] * 2)
    done, text = asks.vision()
    assert done is True
    assert "실물 판 2개" in text and "14, 이 모델이 찾은 것 28" in text


@pytest.mark.skipif(
    not (REAL / "moves.jsonl").exists(), reason="12-23 실물 판의 기록이 이 PC에 없다"
)
def test_a_real_game_gives_labels(tmp_path: Path) -> None:
    """12-23 21:13 실물 판: 먼 보기 두 장 가운데 옆면이 보이는 둘레/03에 13층 탑의 면 28개가 그려지고 깊이와 맞는다.

    답에 적힌 카메라 자세로는 그린 면의 0.66만 깊이와 맞았고, 고친 뒤에는 0.87이다 (한 방향씩 걸음을 줄여 찾던 때는 0.67에서
    멈췄다). 윗면만 보이는 둘레/04는 쓰지 않는다."""
    summary = va.label_game(REAL, tmp_path / "out")
    index = json.loads((tmp_path / "out/index.json").read_text(encoding="utf-8"))
    assert summary["images"] == 1
    item = index["images"][0]
    assert item["view"] == "jenga/보기/둘레/03"
    assert summary["faces"] == 28
    assert item["said_depth_match"] < 0.7
    assert item["depth_match"] > 0.8
    assert len(summary["left"]) == 1
    assert "둘레/04" in summary["left"][0]
    assert "옆을 향한 면" in summary["left"][0]
