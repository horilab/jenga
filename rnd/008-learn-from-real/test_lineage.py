"""`lineage.py`: 실물 시도가 어느 데이터셋 판과 어느 학습에 들어갔나를 학습이 남긴 파일에서 잇는다."""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import episode as ep  # noqa: E402
import lineage as ln  # noqa: E402

A = "2026-12-23_20-48-22_real-push-tower"
B = "2026-12-27_15-47-36_real-push-tower"


def attempt(
    run: str, n: int, kind: ep.Kind, layer: int, index: int, steps: int, frames: int = 0
) -> ep.Episode:
    """시도 하나. 톡·밀기는 판 안의 차례 번호로, 당기기·놓기는 블록으로 이름이 붙는다."""
    name = f"{n:02d}-{kind}" if kind in ("tap", "push") else f"{kind}-{layer:02d}{index:+d}-1"
    action: ep.Action = (
        "push" if kind in ("tap", "push") else ("place" if kind == "place" else "pull")
    )
    return ep.Episode(
        id=f"{run}#{name}",
        run=run,
        source="real",
        kind=kind,
        n=n if kind in ("tap", "push") else None,
        layer=layer,
        index=index,
        steps=[ep.Step(k=k, did=ep.Did(action=action)) for k in range(steps)],
        frames=[ep.Frame(tag=f"tool/{name}/{k}", captured_s=float(k)) for k in range(frames)],
    )


def store(tmp_path: Path) -> Path:
    """실물 판 둘: 앞 판은 밀기 둘과 당기기 하나, 뒤 판은 톡·밀기·걸음 없는 밀기·당기기·놓기."""
    root = tmp_path / "episodes"
    runs = {
        A: [
            attempt(A, 1, "push", 11, 0, 21, frames=30),
            attempt(A, 2, "push", 12, 0, 21, frames=30),
            attempt(A, 0, "pull", 12, 0, 1, frames=4),
        ],
        B: [
            attempt(B, 1, "tap", 9, 0, 6, frames=10),
            attempt(B, 2, "push", 7, 0, 30, frames=40),
            attempt(B, 3, "push", 5, 0, 0, frames=5),
            attempt(B, 0, "pull", 7, 0, 8, frames=4),
            attempt(B, 0, "place", 7, 0, 1, frames=2),
        ],
    }
    for run, episodes in runs.items():
        push = [e for e in episodes if e.kind in ("tap", "push")]
        grip = [e for e in episodes if e.kind in ("pull", "place")]
        records = {
            "push_steps": ep.Record(count=sum(len(e.steps) for e in push), unit="걸음"),
            "pull_steps": ep.Record(
                count=sum(len(e.steps) for e in grip if e.kind == "pull"), unit="걸음"
            ),
            "places": ep.Record(count=sum(1 for e in grip if e.kind == "place"), unit="번"),
            "step_frames": ep.Record(count=sum(len(e.frames) for e in push), unit="장"),
            "grip_frames": ep.Record(count=sum(len(e.frames) for e in grip), unit="장"),
            "far_frames": ep.Record(count=40, unit="장"),
            "joints": ep.Record(count=1000, unit="메시지"),
        }
        card = ep.RunCard(
            run=run, source="real", started="2026-12-27T15:48:52+09:00", records=records
        )
        ep.write_run(root / "real" / run, card, episodes)
    return root


def tries(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps({"tries": rows}), encoding="utf-8")


def a_try(
    run: str, layer: int, index: int, tap: bool = False, pull: bool = False
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "game": f"D:/records/games/{run}",
        "layer": layer,
        "index": index,
        "tap": tap,
    }
    if pull:
        row["pull"] = {"steps": 8}
    return row


def value_training(root: Path, name: str, real: Path, started: float, **args: Any) -> Path:
    """값 망 학습 폴더: 연습 기록 조각 둘과 실물 밀기 파일로 배웠다고 적는다 (지문은 `extract_fit.fit`의 셈)."""
    data = root / "practice"
    data.mkdir(parents=True, exist_ok=True)
    for k in range(2):
        (data / f"part-{k}.npz").write_bytes(b"x" * (10 + k))
    parts, digest = ln.parts_digest([str(data)])
    digest = hashlib.sha256(digest.encode() + real.read_bytes()).hexdigest()
    folder = root / "extract-fit" / name
    folder.mkdir(parents=True)
    note = {
        "args": {"real": str(real), "name": name, **args},
        "data": [str(data)],
        "parts": parts,
        "digest": digest,
        "started": started,
        "real_tries": len(json.loads(real.read_text(encoding="utf-8"))["tries"]),
    }
    (folder / "fit.json").write_text(json.dumps(note), encoding="utf-8")
    (folder / ln.MARK).write_text(f"run-{name}", encoding="utf-8")
    return folder


def motion_training(
    root: Path, group: str, name: str, data: Path, started: float, hold: str
) -> Path:
    """팔 모형 학습 폴더: 재료 폴더의 이름과 지문(`arm_motion.fit`의 셈: 파일 이름과 크기)을 적는다."""
    digest = hashlib.sha256()
    files = sorted(data.glob("*.npz"))
    for file in files:
        digest.update(f"{file.name}:{file.stat().st_size};".encode())
    folder = root / group / name
    folder.mkdir(parents=True)
    note = {
        "dataset": f"arm-motion/{data.name}",
        "digest": digest.hexdigest(),
        "started": started,
        "params": {"games": len(files), "hold": hold},
    }
    (folder / "motion.json").write_text(json.dumps(note), encoding="utf-8")
    (folder / ln.MARK).write_text(f"run-{group}-{name}", encoding="utf-8")
    return folder


def scan(root: Path, episodes: Path) -> tuple[list[ln.Use], ln.Store]:
    s = ln.Store.load(episodes)
    return ln.scan(root, s, root / "lineage"), s


def one(uses: list[ln.Use], record: str, role: str = "learn") -> ln.Use:
    hits = [u for u in uses if u.record == record and u.role == role]
    assert len(hits) == 1, [(u.record, u.role) for u in uses]
    return hits[0]


def later(path: Path, at: float) -> None:
    os.utime(path, (at, at))


def test_record_kinds_are_the_ones_the_episode_store_counts() -> None:
    assert {k: v[0] for k, v in ln.RECORDS.items()} == ep.KINDS


def test_parts_digest_is_the_one_the_value_trainer_writes(tmp_path: Path) -> None:
    import extract_fit

    for k in range(3):
        (tmp_path / f"part-{k}.npz").write_bytes(b"y" * (5 + k))
    (tmp_path / "part-9.tmp.npz").write_bytes(b"z")
    assert ln.parts_digest([str(tmp_path)]) == extract_fit.digest_of([str(tmp_path)])


def test_value_training_is_tied_to_the_attempts_its_real_file_names(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(
        real,
        [a_try(A, 11, 0), a_try(A, 12, 0), a_try(B, 9, 0, tap=True), a_try(B, 7, 0, pull=True)],
    )
    value_training(
        root, "v6", real, started=real.stat().st_mtime - 100
    )  # 파일이 학습 뒤의 것이어도 지문이 맞는다

    uses, _ = scan(root, episodes)

    steps = one(uses, "push_steps")
    assert steps.proof == "digest" and steps.claimed == 4 and steps.mlflow_run == "run-v6"
    assert steps.members == [f"{A}#01-push", f"{A}#02-push", f"{B}#01-tap", f"{B}#02-push"]
    assert one(uses, "pull_steps").members == [f"{B}#pull-07+0-1"]  # 당기기까지 이어 적힌 시도
    assert steps.dataset.startswith("real-push-steps@")
    version = root / "lineage/datasets/real-push-steps" / (steps.dataset.split("@")[1] + ".json")
    assert [m["id"] for m in json.loads(version.read_text(encoding="utf-8"))["members"]] == sorted(
        steps.members
    )


def test_pull_steps_are_not_claimed_when_the_trainer_cut_the_attempt_at_the_grip(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(B, 7, 0, pull=True)])
    value_training(root, "v9", real, started=real.stat().st_mtime + 1, handed=True)

    uses, _ = scan(root, episodes)

    assert [u.record for u in uses] == ["push_steps"]


def test_training_whose_real_file_changed_afterwards_claims_only_its_count(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(A, 11, 0), a_try(A, 12, 0)])
    folder = value_training(root, "v7", real, started=1000.0)
    tries(real, [a_try(A, 11, 0), a_try(A, 12, 0), a_try(B, 7, 0)])  # 다음 판 뒤에 다시 쓰였다

    uses, s = scan(root, episodes)

    use = one(uses, "push_steps")
    assert (use.proof, use.members, use.claimed) == ("changed", [], 2)
    text = "\n".join(
        ln.table(s, json.loads((root / "lineage/lineage.json").read_text(encoding="utf-8")))
    )
    assert "확인하지 못한 학습" in text and "`extract-fit/v7`: 밀기·톡 걸음 2개" in text
    assert (
        "| 밀기·톡 걸음 | 시도 2 (42걸음) | 0/2 |" in text
    )  # 확인하지 못한 것은 들어갔다고 세지 않는다
    assert folder.exists()


def test_saved_copy_of_the_real_file_proves_what_an_older_training_read(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(A, 11, 0)])
    value_training(root, "v4", real, started=1000.0)
    (root / "real_tries-1223.json").write_bytes(real.read_bytes())
    tries(real, [a_try(A, 11, 0), a_try(B, 7, 0)])

    uses, _ = scan(root, episodes)

    assert (one(uses, "push_steps").proof, one(uses, "push_steps").members) == (
        "digest",
        [f"{A}#01-push"],
    )


def test_snapshot_at_the_end_of_training_keeps_the_answer_after_the_inputs_change(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(A, 12, 0), a_try(B, 9, 0, tap=True)])
    folder = value_training(root, "v8", real, started=1000.0)
    (root / "practice/part-7.npz").write_bytes(b"more")  # 연습 기록도 늘어 지문으로는 못 가린다

    got = ln.snapshot(folder)
    tries(real, [a_try(B, 7, 0)])
    uses, _ = scan(root, episodes)

    assert got is not None and (folder / ln.SNAP).exists()
    use = one(uses, "push_steps")
    assert (use.proof, use.members) == ("recorded", [f"{A}#02-push", f"{B}#01-tap"])


def test_training_that_took_nothing_from_real_runs_writes_no_snapshot(tmp_path: Path) -> None:
    folder = tmp_path / "extract-fit/v1"
    folder.mkdir(parents=True)
    (folder / "fit.json").write_text(
        json.dumps({"args": {"real": ""}, "data": []}), encoding="utf-8"
    )

    assert ln.snapshot(folder) is None and not (folder / ln.SNAP).exists()


def vla_training(
    root: Path, pushes: list[tuple[str, str, str]], hold: list[str], **more: Any
) -> Path:
    """SmolVLA 학습 폴더와 그 데이터셋 폴더: 밀기 폴더마다 어느 판의 몇째 시도인지 적혀 있다."""
    data = root / "vla-real/real-v7"
    for name, game, tag in pushes:
        (data / name).mkdir(parents=True)
        (data / name / "meta.json").write_text(
            json.dumps({"source": "real", "game": game, "tag": tag}), encoding="utf-8"
        )
    sim = root / "vla-twin/t2"
    (sim / "s0-001").mkdir(parents=True)
    (sim / "s0-001/meta.json").write_text(json.dumps({"source": "sim"}), encoding="utf-8")
    for d in (data, sim):
        (d / "dataset.json").write_text("{}", encoding="utf-8")
    folder = root / "vla-twin/hold-run2-10-real-v7"
    folder.mkdir(parents=True)
    done = {"hold": hold, "data": [str(data), str(sim)], "total_s": 10.0, **more}
    (folder / "result.json").write_text(json.dumps(done), encoding="utf-8")
    (folder / "loss.jsonl").write_text("", encoding="utf-8")
    (folder / ln.MARK).write_text("run-vla", encoding="utf-8")
    return folder


def test_vla_training_ties_each_push_folder_by_its_number_and_keeps_held_ones_apart(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    pushes = [
        ("run1-11", A, "tool/01-11+0"),
        ("run1-12", A, "tool/02-12+0"),
        ("1227-1547-01-09+0", B, "tool/01-09+0"),
    ]
    vla_training(root, pushes, hold=["run1-12"], real_games=[A, B])

    uses, _ = scan(root, episodes)

    for record in ("push_steps", "step_frames"):
        assert one(uses, record).members == [f"{A}#01-push", f"{B}#01-tap"]
        assert one(uses, record, "held").members == [f"{A}#02-push"]
        assert one(uses, record).proof == "recorded"


def test_vla_dataset_rebuilt_after_a_training_that_named_other_runs_is_not_trusted(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    folder = vla_training(
        root, [("run1-11", A, "tool/01-11+0"), ("x", B, "tool/01-09+0")], hold=[], real_games=[A]
    )
    later(folder / "result.json", (root / "vla-real/real-v7/x/meta.json").stat().st_mtime - 60)

    uses, _ = scan(root, episodes)

    assert not [u for u in uses if u.members]


def test_pull_training_reads_the_real_part_of_its_practice(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    real = root / "pull-practice/real"
    real.mkdir(parents=True)
    meta = [
        {"key": f"D:/x/real-pulls/{A}-12.jsonl#0", "layer": 12, "place": 0, "world": "real"},
        {"key": f"D:/x/real-pulls/{B}.jsonl#0", "layer": 7, "place": 0, "world": "real"},
        {"key": "D:/x/sim#3", "layer": 3, "place": 0, "world": "twin"},
    ]
    np.savez(real / "part-real.npz", meta=np.array(json.dumps(meta)))
    folder = root / "pull-fit/pull-r1"
    folder.mkdir(parents=True)
    note = {"args": {"data": [str(real)]}, "real_tries": 2, "started": real.stat().st_mtime + 100}
    later(real / "part-real.npz", real.stat().st_mtime)
    (folder / "fit.json").write_text(json.dumps(note), encoding="utf-8")
    (folder / ln.MARK).write_text("run-pull", encoding="utf-8")

    uses, _ = scan(root, episodes)

    use = one(uses, "pull_steps")
    assert (use.trainer, use.proof, use.claimed) == ("pull", "untouched", 2)
    assert use.members == [f"{A}#pull-12+0-1", f"{B}#pull-07+0-1"]


def test_vision_model_is_tied_through_its_training_note_and_others_are_listed_unlinked(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    bundles = root / "vision-real"
    for fp in ("8f50214138bd", "f649c2a3b970"):
        folder = bundles / "models" / fp
        folder.mkdir(parents=True)
        source = {"mlflow_run": f"run-{fp}", "dataset": f"jenga/datasets/far-view-games/{fp}.json"}
        (folder / "spec.json").write_text(
            json.dumps({"file": "w.pth", "source": source}), encoding="utf-8"
        )
    train = {
        "dataset": "jenga/datasets/far-view-games/8f50214138bd.json",
        "fingerprint": "8f50214138bd" + "0" * 52,
        "games": [B, "2026-12-13_06-54-44_real-extract-one"],
        "hold": ["2026-12-13_06-54-44_real-extract-one"],
        "test": [A],
    }
    (bundles / "train.json").write_text(json.dumps(train), encoding="utf-8")

    uses, s = scan(root, episodes)

    assert (
        one(uses, "far_frames").members == [B]
        and one(uses, "far_frames").mlflow_run == "run-8f50214138bd"
    )
    assert one(uses, "far_frames", "test").members == [A]
    assert one(uses, "far_frames", "held").unmatched == ["2026-12-13_06-54-44_real-extract-one"]
    book = json.loads((root / "lineage/lineage.json").read_text(encoding="utf-8"))
    assert [x["training"] for x in book["unlinked"]] == ["vision-real/models/f649c2a3b970"]
    text = "\n".join(ln.table(s, book))
    assert f"### {A}" in text and "| 먼 보기 사진 | 40장 | - | 씀 |" in text
    assert "| 먼 보기 사진 | 40장 | 들어감 | - |" in text


def test_table_shows_what_no_training_learned_from_and_each_attempt_of_a_run(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(B, 9, 0, tap=True), a_try(B, 7, 0, pull=True)])
    value_training(root, "v6", real, started=real.stat().st_mtime + 1)
    value_training(root, "v6b", real, started=real.stat().st_mtime + 2)

    uses, s = scan(root, episodes)
    book = json.loads((root / "lineage/lineage.json").read_text(encoding="utf-8"))
    whole = "\n".join(ln.table(s, book))
    run = "\n".join(ln.table(s, book, only="15-47"))

    # 같은 묶음은 같은 데이터셋 판이다
    assert len({u.dataset for u in uses if u.record == "push_steps"}) == 1
    # 모든 판을 합친 줄과 학습의 수
    assert "| 밀기·톡 걸음 | 2 | 시도 4 (78걸음) | 2 | 0 | 2 |" in whole
    assert "| 관절 기록 | 2 | 판 2 (2000메시지) | 0 | 0 | 2 |" in whole
    assert "- 실물 기록을 받은 값 망 학습 2개 (지문이 맞음 2)" in whole
    assert "| 밀기·톡 걸음 | 시도 2 (36걸음) | 2/2 | 0/2 | 값 망 2개 (가장 새 것 v6b) |" in whole
    assert "| 놓기 | 시도 1 (1번) | 0/1 | 0/1 | 없음 |" in whole
    empty = whole.split("배움에 하나도 안 들어간 기록")[1]
    assert (
        "- 관절 기록: 2판" in empty and "- 문 사진: 2판" in empty and "- 밀기·톡 걸음: 1판" in empty
    )
    assert "| 01-tap | 9층 +0 | 6 | 10 | 배움 2 |" in run
    assert "| 03-push | 5층 +0 | 0 | 5 |  |  |  | 없음 |  |" in run  # 걸음 없이 장만 남은 밀기
    assert f"### {A}" not in run


def test_played_model_is_shown_with_the_real_runs_its_training_learned(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(A, 11, 0)])
    folder = value_training(root, "v6", real, started=real.stat().st_mtime + 1)
    card = ep.read_card(episodes / "real" / B)
    card.models.append(
        ep.Model(role="push", name="v6", sha256="0" * 64, path=str(folder / "q.npz"))
    )
    ep.write_run(episodes / "real" / B, card, list(ep.read_episodes(episodes / "real" / B)))

    _, s = scan(root, episodes)
    text = "\n".join(
        ln.table(s, json.loads((root / "lineage/lineage.json").read_text(encoding="utf-8")))
    )

    assert f"둔 모델: v6. 그 학습이 배운 실물 판 1개: {A}" in text


def test_after_training_writes_the_real_inputs_before_it_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import track

    root = tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(A, 11, 0)])
    folder = value_training(root, "v9", real, started=1000.0)
    seen: list[bool] = []

    def upload(argv: list[str]) -> None:
        seen.append((folder / ln.SNAP).exists())

    monkeypatch.setattr(track, "main", upload)
    monkeypatch.setattr(track.importlib.util, "find_spec", lambda name: object())

    assert track.after_training("value", folder) == "run-v9"
    assert seen == [True]
    kept = ln.Inputs.from_json(json.loads((folder / ln.SNAP).read_text(encoding="utf-8")))
    assert (kept.proof, [r.game for r in kept.refs]) == ("recorded", [A])


def test_arm_model_is_tied_to_the_runs_whose_joint_records_it_read(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    data = root / "motion-data"
    data.mkdir(parents=True)
    for run in (A, B):
        (data / f"{run}.npz").write_bytes(b"j" * 30)
    (data / "read.log").write_text("", encoding="utf-8")
    motion_training(root, "motion-a", "model-1", data, started=2000.0, hold=A)
    pieces = root / "motion-servo-data"
    pieces.mkdir()
    piece = "2026-12-11_054053_serve-hori1-016"
    (pieces / f"{piece}.npz").write_bytes(b"s" * 20)
    motion_training(root, "motion-b", "model-1", pieces, started=2000.0, hold=piece)

    uses, s = scan(root, episodes)

    learn, held = one(uses, "joints"), one(uses, "joints", "held")
    assert (learn.members, learn.proof, learn.trainer) == ([B], "digest", "motion")
    assert held.members == [A]
    book = json.loads((root / "lineage/lineage.json").read_text(encoding="utf-8"))
    # 컨트롤러의 서보 기록 조각은 판과 잇는 표가 없다: 들어갔다고 세지 않고 못 이은 것으로 남긴다
    assert [(x["training"], x["count"]) for x in book["unlinked"]] == [("motion-b/model-1", 1)]
    assert "| 관절 기록 | 2 | 판 2 (2000메시지) | 1 | 1 | 0 |" in "\n".join(ln.table(s, book))


def test_arm_model_whose_data_folder_changed_afterwards_claims_only_its_count(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    data = root / "motion-data"
    data.mkdir(parents=True)
    for run in (A, B):
        (data / f"{run}.npz").write_bytes(b"j" * 30)
    motion_training(root, "motion-a", "model-1", data, started=2000.0, hold=A)
    (data / f"{B}.npz").write_bytes(b"j" * 31)  # 학습 뒤에 다시 뽑았다

    uses, _ = scan(root, episodes)

    use = one(uses, "joints")
    assert (use.members, use.proof, use.claimed) == ([], "changed", 2)


def test_gaps_say_in_a_few_lines_what_is_missing(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(A, 11, 0)])
    value_training(root, "v7", real, started=1000.0)
    tries(real, [a_try(B, 9, 0, tap=True), a_try(B, 7, 0, pull=True)])  # 다음 판 뒤에 다시 쓰였다
    value_training(root, "v8", real, started=real.stat().st_mtime + 1)
    games = tmp_path / "games"
    new = "2026-12-28_21-00-00_real-push-tower"
    for name in (A, B, new, "2026-12-28_20-00-00_fake-push-tower"):
        (games / name).mkdir(parents=True)
        (games / name / "game.json").write_text("{}", encoding="utf-8")
    (games / "2026-12-28_19-00-00_real-recover").mkdir()  # 빈 폴더만 남은 판은 세지 않는다
    archive = tmp_path / "archive.txt"
    archive.write_text(
        f"12-27 15:47 games     10개    0.10 GiB  jenga/records/games/{B}\n", encoding="utf-8"
    )

    _, s = scan(root, episodes)
    book = json.loads((root / "lineage/lineage.json").read_text(encoding="utf-8"))
    lines = ln.gaps(s, book, games=games, archive=archive)
    text = "\n".join(lines)

    assert len(lines) <= 8
    assert "옮긴 실물 판 2개" in lines[0]
    # 기록 종류마다: 어느 학습에도 안 쓰인 것 / 있는 것. 무엇으로 배웠는지 확인하지 못한 v7의 것은 쓰였다고 세지 않는다
    assert "밀기·톡 걸음 2/4시도" in lines[1] and "당기기 걸음 1/2시도" in lines[1]
    assert "놓기 1/1시도" in lines[1] and "관절 기록 2/2판" in lines[1]
    # 가장 새 판은 따로: 그 판에서 안 쓰인 것과 다 쓰인 것
    assert lines[2].startswith(f"- 가장 새 판 {B}에서 안 쓰인 것: 놓기 1/1시도")
    assert "다 쓰인 것: 밀기·톡 걸음 2시도, 당기기 걸음 1시도" in lines[2]
    assert "확인하지 못한 학습 1개: v7" in text
    assert f"시도 기록으로 안 옮긴 실물 판 폴더 1개: {new}" in text
    # NAS 목록은 옮긴 판과 아직 안 옮긴 판 폴더 모두에 대 본다
    assert f"NAS 목록에 없는 판 2개: {A}, {new}" in text


def test_tool_attempts_show_up_as_records_no_training_has_read(tmp_path: Path) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    new = "2026-12-28_21-00-00_real-push-tower"
    shot = ep.Frame(tag="tool/stand/001-far0-10ms", captured_s=1.0)
    took = [
        ep.Episode(
            id=f"{new}#take-1",
            run=new,
            source="real",
            kind="take",
            layer=0,
            index=0,
            steps=[ep.Step(k=1, did=ep.Did(action="look"), frames=[shot])],
        ),
        ep.Episode(
            id=f"{new}#stow-1",
            run=new,
            source="real",
            kind="stow",
            layer=0,
            index=0,
            steps=[ep.Step(k=1, did=ep.Did(action="release"))],
        ),
    ]
    records = {
        "tool_steps": ep.Record(count=2, unit="걸음"),
        "tool_frames": ep.Record(count=1, unit="장"),
    }
    card = ep.RunCard(run=new, source="real", started="2026-12-28T21:00:00+09:00", records=records)
    ep.write_run(episodes / "real" / new, card, took)

    _, s = scan(root, episodes)
    book = json.loads((root / "lineage/lineage.json").read_text(encoding="utf-8"))
    lines = ln.gaps(s, book)

    # 통 위의 도구를 집고 둔 기록을 받는 학습이 아직 없다: 생기는 날부터 빈칸으로 뜬다
    assert "도구 집기·두기 걸음 2/2시도" in lines[1] and "도구를 찾는 손목 사진 1/1시도" in lines[1]
    assert lines[2].startswith(f"- 가장 새 판 {new}에서 안 쓰인 것: 도구 집기·두기 걸음 2/2시도")


def test_joint_record_of_a_run_where_the_arm_never_got_a_goal_is_not_a_gap(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    still = "2026-12-22_22-55-00_real-push-tower"
    records = {"joints": ep.Record(count=1637, unit="메시지", usable=0)}
    card = ep.RunCard(
        run=still, source="real", started="2026-12-22T22:55:00+09:00", records=records
    )
    ep.write_run(episodes / "real" / still, card, [])

    uses, s = scan(root, episodes)
    c = ln.counts(s, uses)["joints"]
    text = "\n".join(ln.summary(s, uses))

    # 관절 기록 파일은 세 판에 있지만, 배울 줄이 있는 것은 둘이다 (센 양도 그 둘의 것이다)
    assert (c.runs, sorted(c.every), c.total) == (3, [A, B], 2000)
    assert f"관절 기록: 팔이 목표를 받은 줄이 없어 배울 것이 없는 판 1개 ({still})" in text


def test_scan_command_writes_the_gaps_next_to_the_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    out = root / "lineage"

    ln.main(["scan", str(root), "--episodes", str(episodes), "--out", str(out)])
    capsys.readouterr()
    ln.main(["gaps", str(out)])

    said = capsys.readouterr().out
    assert said == (out / "gaps.txt").read_text(encoding="utf-8")
    assert "옮긴 실물 판 2개" in said and "놓기 1/1시도" in said


def test_scan_keeps_what_it_verified_so_the_answer_survives_a_later_rewrite(
    tmp_path: Path,
) -> None:
    episodes, root = store(tmp_path), tmp_path / "learn"
    root.mkdir()
    real = root / "real_tries.json"
    tries(real, [a_try(A, 11, 0)])
    folder = value_training(root, "v8", real, started=1000.0)
    lost = value_training(root, "v7", real, started=1000.0)
    (lost / "fit.json").write_text(
        (lost / "fit.json").read_text(encoding="utf-8").replace('"digest": "', '"digest": "0'),
        encoding="utf-8",
    )

    first, _ = scan(root, episodes)
    tries(real, [a_try(A, 11, 0), a_try(B, 7, 0)])  # 다음 판 뒤에 다시 쓰였다
    second, _ = scan(root, episodes)

    v8 = [next(u for u in uses if u.name == "v8") for uses in (first, second)]
    assert [(u.proof, u.members) for u in v8] == [("digest", [f"{A}#01-push"])] * 2
    assert json.loads((folder / ln.SNAP).read_text(encoding="utf-8"))["proof"] == "digest"
    # 확인하지 못한 학습은 적어 두지 않는다: 나중에 사본을 찾으면 그때 이어진다
    assert not (lost / ln.SNAP).exists()
