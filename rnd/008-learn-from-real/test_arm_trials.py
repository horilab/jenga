"""실물 팔 학습기의 시험 (`arm_trials.py`). 실물에는 닿지 않는다: 명령 글은 글로만 보고, 고리는 가짜 팔로 돈다.

사용자 (12-24): "로봇 덜덜덜 떨리는거 포함해서 로봇 움직임 그것도 … 강화학습이나 vla 로 잡아달라고". 사람이 값을 고르는 것이 아니라
팔이 해 보고 재고 고쳐 가야 하고, 다음 판은 앞 판의 기록에서 이어 배워야 한다."""

import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arm_trials as at  # noqa: E402

TRIAL_RS = at.HORIBOT / "crates/controller/src/trial.rs"
OLD_RUN = at.HORIBOT / "records/run/2026-11-29_022123_run-hori1"


def dry(folder: Path, budget: int, *more: str) -> dict[str, Any]:
    """가짜 팔로 한 판. MLflow에는 올리지 않는다."""
    argv = ["dry", "--joints", "j1,j3", "--budget", str(budget), "--folder", str(folder)]
    return at.main([*argv, "--repeats", "2", "--no-track", *more])


# ---- 명령 글 ----


def test_the_ranges_are_the_ones_the_controller_takes() -> None:
    if not TRIAL_RS.exists():
        pytest.skip("horibot 레포가 옆에 없다")
    text = TRIAL_RS.read_text(encoding="utf-8")
    names = {
        "p_gain": "P_GAIN",
        "d_gain": "D_GAIN",
        "i_gain": "I_GAIN",
        "min_starting_torque": "MIN_STARTING_TORQUE",
        "dead_zone": "DEAD_ZONE_POSITIVE",
    }
    for ours, theirs in names.items():
        found = re.search(rf"\(reg::{theirs}, (\d+), (\d+)\)", text)
        assert found, theirs
        assert (at.KNOBS[ours].low, at.KNOBS[ours].high) == tuple(map(float, found.groups()))
    for ours in ("max_speed_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3"):
        found = re.search(rf'\("{ours}", ([\d.]+)\)', text)
        assert found and at.KNOBS[ours].high == float(found.group(1))
    assert at.KNOBS["sag_gain_per_s"].high == 5.0 and "MAX_SAG_GAIN: f64 = 5.0" in text


def test_trial_words_hold_only_names_and_values_the_controller_takes() -> None:
    words = at.trial_words({"j3:p_gain": 20, "j3:dead_zone": 1, "lead_s": 0.12})
    assert words == [
        "j3:dead_zone_positive=1",
        "j3:dead_zone_negative=1",
        "j3:p_gain=20",
        "lead_s=0.12",
    ]
    wrong: list[at.Values] = [
        {"j3:p_gain": 70},  # 범위 밖
        {"j3:p_gain": 20.5},  # 정수여야 한다
        {"j3:torque_limit": 1000},  # 모르는 이름
        {"p_gain": 20},  # 관절을 적어야 한다 (안 적으면 모든 관절에 쓰인다)
        {"j3:lead_s": 0.1},  # 실행 루프 하나라 관절을 적지 않는다
        {"j9:p_gain": 20},
        {"lead_s": float("nan")},
        {"j3:max_speed_deg_s": 0},  # 0은 받지 않는다
    ]
    for bad in wrong:
        with pytest.raises(ValueError):
            at.trial_words(bad)
    # 순서 안의 trial 단계는 이동 한계를 받지 않는다
    with pytest.raises(ValueError):
        at.trial_words({"j3:max_speed_deg_s": 20}, in_script=True)


def test_the_run_command_is_the_controllers_own_run_command() -> None:
    script = "data/scripts/tuning/arm.toml"
    text = at.run_command(script, {"j1:p_gain": 18, "lead_s": 0.1})
    words = shlex.split(text)
    assert words[:3] == ["cd", at.PI_RELEASE, "&&"]
    assert "run" in words and words[words.index("--script") + 1] == script
    assert words[words.index("--records") + 1] == at.PI_RECORDS
    trials = [words[k + 1] for k, w in enumerate(words) if w == "--trial"]
    assert trials == ["j1:p_gain=18", "lead_s=0.1"]
    assert "--yes" in words
    # 움직이지 않고 보기만 할 때는 --yes가 없다. 세울 손(게임패드)은 끄라고 할 때만 끈다
    look = shlex.split(at.run_command(script, {}, go=False))
    assert "--yes" not in look and "--no-gamepad" not in look
    assert "--no-gamepad" in shlex.split(at.run_command(script, {}, gamepad=False))
    # 껍데기에 다른 명령이 끼어들 이름은 받지 않는다
    with pytest.raises(ValueError):
        at.run_command("a.toml; reboot", {})
    with pytest.raises(ValueError):
        at.fetch_command("../../etc")


def test_enter_is_sent_only_when_the_arm_is_seated() -> None:
    ask = ">> A를 누를 차례: 아래팔이 선반에 앉았으면 (다음에 토크를 끈다)"
    seated = ">> A 누를 차례 | j1~j6 -55 52 154 329 17 0 | 부하 j3 1% | 33°C"
    raised = ">> A 누를 차례 | j1~j6 -55 42 154 329 0 0 | 부하 j3 9% | 33°C"
    watch = at.Watch()
    assert not watch.hear(ask)
    assert not watch.hear(raised)
    assert watch.hear(seated)
    assert not watch.hear(seated)  # 한 번만 보낸다
    # 다른 멈춤과 움직이는 동안의 Enter는 정지라 보내지 않는다
    other = at.Watch()
    assert not other.hear(">> A를 누를 차례: 짐을 쥐었으면")
    assert not other.hear(seated)
    assert not at.Watch().hear("지켜보기 (위험할 때만 B) | j1~j6 -55 52 154 329 17 0 | 33°C")


# ---- 기록 읽기와 위험 신호 ----


def test_a_real_run_record_is_read_and_scored() -> None:
    if not (OLD_RUN / "samples.csv").exists():
        pytest.skip("실물 기록이 이 PC에 없다")
    found = at.score(at.metrics_tool().load_record(OLD_RUN))
    # arm.toml: J1 ~ J3을 7.5, 15°/s로 오가고 끝마다 버틴다
    for joint in ("j1", "j2", "j3"):
        assert {"fast+", "fast-", "still"} <= set(found[joint])
    row = found["j1"]["still"]
    assert row["reward"] == pytest.approx(-sum(row["terms"].values()))
    assert row["metrics"]["off_ticks"] < 3
    assert at.dangers(OLD_RUN) == []


def broken(folder: Path, change: dict[str, Any], column: str = "", value: int = 0) -> list[str]:
    """가짜 기록에서 meta.json이나 한 칸을 바꾸고 위험 신호를 본다."""
    arm = at.FakeArm(folder, seed=1)
    text = at.compose([at.Piece("now", {})], ["j1"])
    record = arm.run(text, {})
    meta = json.loads((record / "meta.json").read_text(encoding="utf-8"))
    (record / "meta.json").write_text(json.dumps({**meta, **change}), encoding="utf-8")
    if column:
        lines = (record / "samples.csv").read_text(encoding="utf-8").splitlines()
        k = lines[0].split(",").index(column)
        for n in range(len(lines) // 2, len(lines) // 2 + 150):
            cells = lines[n].split(",")
            cells[k] = str(value)
            lines[n] = ",".join(cells)
        (record / "samples.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return at.dangers(record)


def test_danger_signs_are_seen_in_the_record(tmp_path: Path) -> None:
    assert broken(tmp_path / "a", {}) == []
    assert broken(tmp_path / "b", {"end": "stopped", "result": "사람이 멈췄다"})
    assert broken(tmp_path / "c", {}, "mode", 9)  # 고장
    assert broken(tmp_path / "d", {}, "j3_status", 32)  # 서보의 과부하 비트
    assert broken(tmp_path / "e", {}, "j2_temperature", 50)
    assert broken(tmp_path / "f", {"trial": {"restored": "j3: 응답이 없다"}})
    lost = {"3": {"ok": 100, "no_reply": 9, "bad_reply": 0, "consecutive_failures": 4}}
    assert broken(tmp_path / "g", {"link_stats": lost})


def test_the_loop_stops_at_the_first_danger(tmp_path: Path) -> None:
    done = dry(tmp_path, 20, "--fault-at", "2")
    assert done["ended"] == "위험 신호"
    rows = at.load_trials(tmp_path / "trials.jsonl")
    # 두 번째 판에서 서고, 그 뒤로는 아무것도 돌리지 않는다 (마지막 견주기도 안 한다)
    assert {r["batch"] for r in rows} == {1, 2}
    assert all(r["danger"] for r in rows if r["batch"] == 2)
    assert not [r for r in rows if r["role"].startswith("check")]


# ---- 배우기 ----


def test_new_values_start_close_to_the_present_values() -> None:
    learner = at.Learner([], ["j1", "j3"], at.DEFAULT_KNOBS, at.present(["j1", "j3"]), seed=0)
    for values in learner.ask(6):
        at.trial_words(values, in_script=True)
        for key, value in values.items():
            knob = at.KNOBS[key.split(":")[-1]]
            far = abs(value - learner.now[key])
            zone = at.ZONE_START * (knob.high - knob.low)
            # 정수는 구역이 좁아도 한 칸은 움직인다 (안 그러면 불감대는 영영 해 보지 못한다)
            assert far <= (max(zone + 0.5, 1) if knob.whole else zone) + 1e-9


def reward_row(run: str, piece: int, values: dict[str, float], reward: float) -> dict[str, Any]:
    kinds = {"still": {"reward": reward, "reach": 0.3, "terms": {}, "metrics": {}}}
    return {
        "source": "real",
        "script": "slow-push",
        "run": run,
        "batch": 1,
        "piece": piece,
        "role": "learn" if values else "now",
        "values": values,
        "scores": {"j1": kinds},
        "danger": [],
    }


def test_the_zone_steps_back_when_things_get_worse() -> None:
    now = at.present(["j1"])
    rows = [reward_row("a", 0, now, -2.0) | {"role": "now"}]
    rows += [reward_row("a", k, now | {"j1:p_gain": 16 + 2 * k}, -4.0 - k) for k in (1, 2, 3)]
    learner = at.Learner(rows, ["j1"], ["p_gain", "d_gain"], now, seed=0)
    assert learner.radius < at.ZONE_START
    assert learner.center == {k: now[k] for k in learner.center}


def test_it_goes_on_from_the_record_and_does_not_repeat_a_try(tmp_path: Path) -> None:
    dry(tmp_path, 7)
    before = at.load_trials(tmp_path / "trials.jsonl")
    dry(tmp_path, 7)
    after = at.load_trials(tmp_path / "trials.jsonl")
    assert after[: len(before)] == before
    tried = [json.dumps(r["values"], sort_keys=True) for r in after if r["role"] == "learn"]
    assert len(tried) == 14 and len(set(tried)) == 14
    # 둘째 판의 첫 배우기는 첫 판의 기록을 읽고 고른다: 기록 없이 고른 것과 다르다
    joints = ["j1", "j3"]
    fresh = at.Learner([], joints, at.DEFAULT_KNOBS, at.present(joints), seed=3).ask(3)
    again = at.Learner(before, joints, at.DEFAULT_KNOBS, at.present(joints), seed=3)
    assert again.seen > 0 and again.ask(3) != fresh


def test_on_the_fake_arm_it_ends_no_worse_than_it_started(tmp_path: Path) -> None:
    done = dry(tmp_path, 14)
    assert done["ended"] == "끝까지"
    check = done["check"]["one"]
    assert check["repeats"] == 2
    # 지금 값보다 잡음 넘게 나쁘지 않다. 더 나은 값을 못 찾았으면 지금 값 그대로다
    assert check["mean"] >= -max(2 * check["error"], 0.5)
    assert (tmp_path / "trials.jsonl").exists()
    note = json.loads((Path(done["session"]) / "motion.json").read_text(encoding="utf-8"))
    assert note["kind"] == "trials-dry"
    # 가짜 팔로 돈 것은 실물 판으로 세지 않는다
    assert not (tmp_path / "real-motion-runs.json").exists()


def test_the_check_tells_a_difference_from_noise() -> None:
    rng = np.random.default_rng(0)
    clear = at.compare(rng.normal(-5, 0.3, 5), rng.normal(-3, 0.3, 5))
    same = at.compare(np.array([-5.0, -4, -6, -5, -4]), np.array([-4.0, -6, -5, -4, -5]))
    assert clear["beyond_noise"] and clear["mean"] > 0
    assert not same["beyond_noise"]


def test_the_composed_script_holds_a_try_per_piece_and_ends_at_rest() -> None:
    pieces = [at.Piece("now", {"j3:p_gain": 16}), at.Piece("learn", {"j3:p_gain": 20})]
    text = at.compose(pieces, ["j1", "j2", "j3", "j4"])
    steps = at.steps_of(text)
    trials = [s["trial"] for s in steps if "trial" in s]
    assert trials == [["j3:p_gain=16"], ["j3:p_gain=20"], []]  # 끝에는 처음 값으로 되돌린다
    assert steps[-1] == {"release": True}
    assert [s["move"] for s in steps if "move" in s][-2:] == ["rest_above", "rest"]
    for piece in pieces:
        assert 0 < piece.first < piece.last


FAKE_SSH = """
import json, sys, tarfile, time
from pathlib import Path

home, command = Path(sys.argv[1]), sys.argv[-1]
sys.stdout.reconfigure(encoding="utf-8")
with (home / "asked.txt").open("a", encoding="utf-8") as f:
    f.write(command.replace(chr(10), " ") + chr(10))
if "cat >" in command:
    (home / "sent.toml").write_bytes(sys.stdin.buffer.read())
elif "tar " in command:
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as tar:
        tar.add(home / "record", arcname=command.split()[-1])
else:
    moving = "지켜보기 (위험할 때만 B) | j1~j6 -46 56 120 184 50 0 | 부하 j3 1% | 33°C"
    print(moving, end=chr(13), flush=True)
    print("\\n>> A를 누를 차례: 아래팔이 선반에 앉았으면 (다음에 토크를 끈다)", flush=True)
    print(">> A 누를 차례 | j1~j6 -55 52 154 329 17 0 | 부하 j3 1% | 33°C", end=chr(13), flush=True)
    sys.stdin.buffer.readline()
    print()
    print("기록: /var/lib/horilab/records/run/2026-12-25_090000_run-hori1", flush=True)
"""


def test_the_real_way_sends_presses_once_and_brings_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ssh 자리에 가짜 프로그램을 끼워, 보내기 → 돌리기 → 선반의 Enter → 기록 받기를 이 PC에서 끝까지 본다."""
    text = at.compose([at.Piece("now", at.present(["j1"]))], ["j1"])
    made = at.FakeArm(tmp_path, seed=1).run(text, {})
    made.rename(tmp_path / "record")
    (tmp_path / "ssh.py").write_text(FAKE_SSH, encoding="utf-8")
    monkeypatch.setattr(at, "SSH", [sys.executable, str(tmp_path / "ssh.py"), str(tmp_path)])
    arm = at.RealArm(tmp_path / "here", gamepad=True, stop=tmp_path / "stop")
    record = arm.run(text, {})
    assert (tmp_path / "sent.toml").read_text(encoding="utf-8") == text
    assert record.name == "2026-12-25_090000_run-hori1" and not at.dangers(record)
    asked = (tmp_path / "asked.txt").read_text(encoding="utf-8").splitlines()
    assert len(asked) == 3 and "--yes" in asked[1] and "--trial" not in asked[1]


FAKE_WAIT = """
import json, os, sys, threading, time
from pathlib import Path

home, scene = Path(sys.argv[1]), sys.argv[-1]
sys.stdout.reconfigure(encoding="utf-8")
presses = []


def read():
    while sys.stdin.buffer.readline():
        presses.append(time.monotonic())


threading.Thread(target=read, daemon=True).start()
asks = {
    "start": "게임패드를 들고 팔 옆에 섰으면 A를 누른다. 토크를 켜고 순서를 시작한다",
    "raised": "아래팔이 선반에 앉았으면 (다음에 토크를 끈다)",
}
print("\\n>> A를 누를 차례: " + asks[scene], flush=True)
print(">> A 누를 차례 | j1~j6 -55 42 154 329 0 0 | 33°C", end=chr(13), flush=True)
(home / "stop").touch()
time.sleep(1.0)
waiting = len(presses)
print("지켜보기 (위험할 때만 B) | j1~j6 -55 42 154 329 0 0 | 33°C", end=chr(13), flush=True)
time.sleep(1.0)
(home / "presses.json").write_text(json.dumps([waiting, len(presses)]))
sys.stdout.flush()
os._exit(0)  # 읽는 스레드가 표준 입력을 잡고 있어 보통의 끝내기는 걸린다
"""


@pytest.mark.parametrize("scene", ["start", "raised"])
def test_a_stop_is_pressed_only_while_the_arm_moves(
    scene: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """멈추라는 Enter는 움직이거나 버티는 동안에만 정지다. 사람이 누르기를 기다리는 자리에서는 "다음"이라, 시작 물음에서는 버려지고
    선반 물음에서는 팔이 들려 있어도 토크를 끄게 한다. 그 자리에서는 보내지 않고, 움직이기 시작하면 그때 보낸다."""
    (tmp_path / "ssh.py").write_text(FAKE_WAIT, encoding="utf-8")
    monkeypatch.setattr(at, "SSH", [sys.executable, str(tmp_path / "ssh.py"), str(tmp_path)])
    arm = at.RealArm(tmp_path / "here", gamepad=True, stop=tmp_path / "stop")
    arm.drive(scene)
    assert json.loads((tmp_path / "presses.json").read_text(encoding="utf-8")) == [0, 1]


def test_the_ask_is_met_only_by_a_gain_measured_on_the_real_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """요구 목록의 "움직임도 강화학습으로"는 실물 팔에서 해 본 것만으로는 됨이 아니다: 마지막 견주기에서 찾은 값이 지금 값보다 잡음
    넘게 나았어야 한다."""
    import asks

    monkeypatch.setattr(asks, "B", tmp_path)

    def session(name: str, check: dict[str, Any] | None) -> dict[str, Any]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "result.json").write_text(json.dumps({"check": check}), encoding="utf-8")
        return {"session": str(folder), "tries": 28}

    within = {"one": {"repeats": 5, "mean": 0.4, "beyond_noise": False}, "by_kind": None}
    worse = {"one": {"repeats": 5, "mean": -1.2, "beyond_noise": True}}
    runs = [session("a", within), session("b", None), session("c", worse)]
    (tmp_path / "real-motion-runs.json").write_text(json.dumps(runs), encoding="utf-8")
    done, text = asks.motion()
    assert not done and "스스로 값을 해 보고 고른 판 3" in text and "나아진 판 0" in text
    better = {"one": within["one"], "policy": {"repeats": 5, "mean": 0.9, "beyond_noise": True}}
    runs.append(session("d", better))
    (tmp_path / "real-motion-runs.json").write_text(json.dumps(runs), encoding="utf-8")
    done, text = asks.motion()
    assert done and "나아진 판 1" in text


def test_a_record_without_a_tick_is_a_danger_not_a_crash(tmp_path: Path) -> None:
    text = at.compose([at.Piece("now", at.present(["j1"]))], ["j1"])
    record = at.FakeArm(tmp_path, seed=1).run(text, {})
    samples = record / "samples.csv"
    samples.write_text(samples.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    assert any("비어" in d for d in at.dangers(record))


def test_the_zone_does_not_widen_on_luck_alone() -> None:
    """값이 점수에 아무 영향이 없으면 (잡음뿐이면) 구역이 처음보다 넓어지지 않는다."""
    now, rng = at.present(["j1"]), np.random.default_rng(0)
    wider = 0
    for seed in range(10):
        rows: list[dict[str, Any]] = []
        for batch in range(1, 4):
            values = at.Learner(rows, ["j1"], at.DEFAULT_KNOBS, now, seed=seed).ask(7)
            for n, v in enumerate([now, *values]):
                scores = {
                    "j1": {
                        k: {"reward": -3 + float(rng.normal()), "reach": 0.19}
                        for k in ("slow+", "slow-", "step", "still")
                    }
                }
                rows.append(
                    {
                        "source": "real",
                        "script": "slow-push",
                        "run": f"r{batch}",
                        "batch": batch,
                        "role": "learn" if n else "now",
                        "values": v,
                        "scores": scores,
                        "danger": [],
                    }
                )
        wider += at.Learner(rows, ["j1"], at.DEFAULT_KNOBS, now).radius > at.ZONE_START
    assert wider <= 1
