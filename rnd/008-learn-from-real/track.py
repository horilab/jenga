"""갈래 008의 학습을 NAS의 MLflow에 남긴다 (jenga 0008의 1과 같은 곳, `horilab_learn.tracking`).

실행 하나 = 학습 하나다. 설정, 쓴 연습 기록(자리와 지문), 학습 곡선, 가중치 파일을 올린다. 학습 뒤에 나오는 견준 결과(트윈의 처음
보는 탑, 12-23 실물 밀기 여섯)는 같은 실행에 덧붙인다. 실행 id는 학습 폴더의 `mlflow_run.txt`에 적어 둔다.

실험은 다섯이다: `extract-value`(빼기 환경의 값 망과 견줄 규칙), `pull-value`(당기기의 값 망과 이득 망), `push-vla`(SmolVLA), `push-teacher`(밀기
교사, PPO), `arm-motion`(팔 움직임).

학습 코드는 끝날 때 `after_training`을 불러 스스로 올린다 (구조 검사가 본다). 못 올리면 그 학습은 실패로 끝나고 결과 파일은
남는다: `sync`가 실행 id가 없는 학습 폴더를 찾아 다시 올린다.

`after_training`은 올리기 전에 그 학습이 실물 판에서 받은 것(어느 판의 어느 시도)을 학습 폴더에 적는다 (`lineage.snapshot`,
`real_inputs.json`): 입력 파일은 판마다 다시 쓰이므로 학습이 끝난 그때 적어야 나중에 무엇으로 배웠는지 안다. 올릴 때 그 파일과
배운 판 이름을 실행에 붙인다 (`real_inputs`). 판과 시도와 학습을 한 표로 잇는 것은 `lineage.py`다.

    python track.py value <fit 폴더> [--name v1-iql] [--param key=value ...]
    python track.py eval <fit 폴더> <견준 판 폴더>     # 처음 보는 탑에서 견준 결과(extract.py show가 쓴 summary.json)
    python track.py real <fit 폴더>                     # 실물 밀기 여섯에 대 본 것 (extract_fit.py real이 쓴 real.json)
    python track.py baseline <이름> <견준 판 폴더>      # 배운 것이 아닌 견줄 규칙
    python track.py vla <hold-* 폴더> [--name ...]
    python track.py teacher <교사 폴더> [--name ...]
    python track.py sync <폴더>                         # 아래 폴더에서 올리지 못한 학습을 찾아 올린다
    python track.py list
    python track.py table <fit 폴더들의 폴더> <견준 판 폴더들의 폴더>   # 바퀴마다 한 줄 (파일에서 읽는다)
"""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

VALUE, VLA, TEACHER, MOTION = "extract-value", "push-vla", "push-teacher", "arm-motion"
PULL = "pull-value"
MARK = "mlflow_run.txt"
HERE = Path(__file__).parent
BRANCH = "rnd/008-learn-from-real"


def uri() -> str:
    from horilab_archive.settings import Settings

    return Settings.load().mlflow_uri


def client() -> Any:
    import os

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(uri())
    return mlflow.MlflowClient()


def commit() -> str:
    """이 코드의 커밋. 고친 것이 남아 있으면 +를 붙인다."""
    try:
        head = subprocess.run(
            ["git", "-C", str(HERE), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(HERE), "status", "--porcelain", "--", "."],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return head + ("+" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def tags(kind: str) -> dict[str, str]:
    return {"branch": BRANCH, "kind": kind, "code": commit()}


def remember(folder: Path, run: str) -> None:
    (folder / MARK).write_text(run, encoding="utf-8")


def real_inputs(folder: Path, run: str) -> None:
    """학습이 끝날 때 적어 둔 실물 입력(`lineage.snapshot`)이 있으면 실행에 붙인다: 배운 실물 판의 이름과 그 파일."""
    import lineage

    file = folder / lineage.SNAP
    if not file.exists():
        return
    got = lineage.Inputs.from_json(json.loads(file.read_text(encoding="utf-8")))
    games = sorted({Path(r.game.replace("\\", "/")).name for r in got.refs if r.role == "learn"})
    c = client()
    c.set_tag(run, "real_runs", ",".join(games))
    c.set_tag(run, "real_proof", got.proof)
    c.log_artifact(run, str(file), "lineage")


def run_of(folder: Path) -> str:
    file = folder / MARK
    if not file.exists():
        raise SystemExit(f"{folder}에 실행 id가 없다: 먼저 value나 vla로 올린다")
    return file.read_text(encoding="utf-8").strip()


def extra(pairs: list[str]) -> dict[str, str]:
    return dict(p.split("=", 1) for p in pairs)


def value(o: argparse.Namespace) -> None:
    from horilab_learn.tracking import log_training

    folder = Path(o.folder)
    note = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    args = {k: v for k, v in note.get("args", {}).items() if k not in ("data", "out")}
    params = {
        "how": note["how"],
        **args,
        **extra(o.param),
        "tries": note["tries"],
        "steps": note["steps"],
        "draws": note["draws"],
        "towers": note.get("towers", ""),
        "parts": note.get("parts", ""),
        "data": ",".join(Path(d).name for d in note["data"]),
    }
    metrics = {
        k: float(note[k])
        for k in ("behaviour_score", "held_floor", "held_first_value", "agree", "seconds")
        if note.get(k) is not None
    }
    for end, count in note["ends"].items():
        metrics[f"data_{end}_share"] = count / note["tries"]
    history: list[tuple[str, float, int]] = []
    for row in note["log"]:
        if "net" in row:
            history.append((f"mc_train_net{row['net']}", float(row["train"]), int(row["epoch"])))
            history.append((f"mc_held_net{row['net']}", float(row["held_mc"]), int(row["epoch"])))
        else:
            for key, v in row.items():
                if key != "round":
                    history.append((f"round_{key}", float(v), int(row["round"])))
    digest = (
        note.get("digest")
        or hashlib.sha256(f"{note['tries']}/{note['steps']}".encode()).hexdigest()
    )
    ended = float(note.get("ended", (folder / "fit.json").stat().st_mtime))
    started = float(note.get("started", ended - float(note.get("seconds", 0))))
    files = {"model": folder / "q.npz", "fit": folder / "fit.json"}
    if (log := folder.with_suffix(".log")).exists():
        files["log"] = log
    run = log_training(
        uri(),
        experiment=VALUE,
        run_name=o.name or folder.name,
        params=params,
        metrics=metrics,
        dataset=("extract/" + "+".join(Path(d).name for d in note["data"]), digest),
        files=files,
        tags=tags("value-net"),
        history=history,
        window=(started, ended),
    )
    remember(folder, run)
    real_inputs(folder, run)
    print(f"{VALUE}: {o.name or folder.name} → 실행 {run}")
    if (folder / "real.json").exists():
        real(o)


def eval_metrics(folder: Path) -> dict[str, float]:
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    out = {
        "eval_games": s["games"],
        "eval_attempts": s["attempts"],
        "eval_goal_games": s["goal_games"],
        "eval_goal_rate": s["goal_games"] / s["games"],
        "eval_fell_games": s["fell_games"],
        "eval_fell_rate": s["fell_games"] / s["games"],
        "eval_outs": s["outs"],
        "eval_clean_outs": s["clean_outs"],
        "eval_outs_per_game": s["outs"] / s["games"],
        "eval_score": s["score"],
    }
    for key, count in s["results"].items():
        out[f"eval_{key.replace('-', '_')}_share"] = count / s["attempts"]
    return {k: float(v) for k, v in out.items()}


def evaluated(o: argparse.Namespace) -> None:
    c, run = client(), run_of(Path(o.folder))
    for key, v in eval_metrics(Path(o.eval)).items():
        c.log_metric(run, key, v)
    c.set_tag(run, "eval", Path(o.eval).name)
    for name in ("summary.json", "show.txt"):
        if (Path(o.eval) / name).exists():
            c.log_artifact(run, str(Path(o.eval) / name), "eval")
    print(f"{Path(o.folder).name}: 견준 결과를 실행 {run}에 덧붙임")


def real(o: argparse.Namespace) -> None:
    c, run = client(), run_of(Path(o.folder))
    file = Path(o.folder) / "real.json"
    found = json.loads(file.read_text(encoding="utf-8"))
    c.log_metric(run, "real6_right", float(found["right"]))
    for p in found["pushes"]:
        c.log_metric(run, f"real_{p['push'].replace('-', '_')}_right", float(p["right"]))
    c.log_artifact(run, str(file), "real")
    print(
        f"{Path(o.folder).name}: 실물 밀기 여섯에 대 본 것({found['right']}/6)을 실행 {run}에 덧붙임"
    )


def baseline(o: argparse.Namespace) -> None:
    from horilab_learn.tracking import log_training

    folder = Path(o.eval)
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    at = (folder / "summary.json").stat().st_mtime
    run = log_training(
        uri(),
        experiment=VALUE,
        run_name=o.name,
        params={"how": "rule", "who": o.name, "tries_per_game": s["tries"], **extra(o.param)},
        metrics=eval_metrics(folder),
        dataset=(f"extract/eval-seeds-{s['seeds'][0]}-{s['seeds'][1]}", "0" * 16),
        files={"eval": folder / "summary.json"},
        tags=tags("baseline"),
        window=(at, at),
    )
    remember(folder, run)
    print(f"{VALUE}: {o.name} → 실행 {run}")


def vla(o: argparse.Namespace) -> None:
    from horilab_learn.tracking import log_training

    folder = Path(o.folder)
    done = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    params = {
        k: v
        for k, v in done.items()
        if not isinstance(v, (dict, list)) and k not in ("total_s", "load_and_train_s")
    }
    params["hold"] = done["hold"] if isinstance(done["hold"], str) else ",".join(done["hold"])
    params["base"] = "lerobot/smolvla_base"
    if "real_games" in done:
        # 배운 실물 판의 수와, 실물 걸음의 답을 붙인 값 망 (빈 이름은 실물에서 한 대로)
        params["real_games"] = len(done["real_games"])
        params["real_labels"] = ",".join(x or "as-done" for x in done.get("real_labels", []))
    params.update(extra(o.param))
    metrics: dict[str, float] = {}
    # before는 가르치기 전의 가중치가 배운 적 없는 실물 판의 걸음에서 낸 점수다 (`vla_fit.py marks`의 fresh, 판 뒤의 `vla_again.sh`)
    # held_sim은 빼 둔 트윈 탑의 걸음이다 (`vla_fit.py fit --hold-sim`): 참값이 있어 본 것을 말한 점수는 여기서 잰다
    sides = {
        "held": done.get("held"),
        "held_sim": done.get("held_sim"),
        "learn": done.get("learn"),
        "before": (done.get("before") or {}).get("fresh"),
    }
    for side, got in sides.items():
        for key in (
            "mae_mm",
            "usual_mae_mm",
            "swapped_shift_mm",
            "steps",
            "same_stop",
            "same_move",
        ):
            if got and got.get(key) is not None:
                metrics[f"{side}_{key}"] = float(got[key])
        # 본 것을 말한 점수 (`vla_marks.said_score`): 칸마다 틀림, 그림 없이 낼 수 있는 답의 틀림, 그림을 따라간 몫
        for cell, marks in ((got or {}).get("said") or {}).items():
            for key, v in marks.items():
                if v is not None:
                    metrics[f"{side}_say_{cell}_{key}"] = float(v)
    for key in ("step_s", "peak_GB", "total_s"):
        if key in done:
            metrics[key] = float(done[key])
    history: list[tuple[str, float, int]] = []
    for line in (folder / "loss.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for key, v in row.items():
            if key != "k" and isinstance(v, (int, float)):
                history.append((key, float(v), int(row["k"])))
    data = done.get("data") or ["vla-a/dataset"]
    digest = hashlib.sha256()
    for d in data:
        index = Path(d) / "dataset.json"
        digest.update(index.read_bytes() if index.exists() else str(d).encode())
    files = {name: folder / name for name in ("result.json", "held.csv", "learn.csv", "loss.jsonl")}
    if o.weights and (folder / "expert.safetensors").exists():
        files["model"] = folder / "expert.safetensors"
        files["spec"] = folder / "spec.json"
    ended = (folder / "result.json").stat().st_mtime
    run = log_training(
        uri(),
        experiment=VLA,
        run_name=o.name or folder.name,
        params=params,
        metrics=metrics,
        dataset=(
            "vla/" + "+".join(Path(d).parent.name + "-" + Path(d).name for d in data),
            digest.hexdigest(),
        ),
        files={k: v for k, v in files.items() if v.exists()},
        tags=tags("smolvla"),
        history=history,
        window=(ended - float(done.get("total_s", 0.0)), ended),
    )
    remember(folder, run)
    real_inputs(folder, run)
    print(f"{VLA}: {o.name or folder.name} → 실행 {run}")


def teacher(o: argparse.Namespace) -> None:
    """밀기 교사(`teach.py train`, PPO): 폴더에 `horilab_learn.rl.train`이 쓴 log.jsonl, policy.npz, policy.pt가 있다."""
    import numpy as np

    from horilab_learn.tracking import log_training

    folder = Path(o.folder)
    rows = [
        json.loads(line)
        for line in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = json.loads(str(np.load(folder / "policy.npz")["meta"]))
    book = Path(str(meta.get("book", "")))
    last = rows[-1]
    params = {
        "how": "ppo",
        "iterations": last["iteration"],
        "decisions": last["decisions"],
        "book": book.name,
        **{f"reward_{k}": v for k, v in meta.get("reward", {}).items()},
        **extra(o.param),
    }
    tail = rows[-max(1, len(rows) // 10) :]
    metrics = {
        f"last_{key}": sum(float(r[key]) for r in tail if key in r) / len(tail)
        for key in ("reward", "out", "dragged", "fell", "stopped", "looks")
    }
    metrics["seconds"] = float(last["seconds"])
    history = [
        (key, float(v), int(r["iteration"]))
        for r in rows
        for key, v in r.items()
        if key not in ("iteration", "decisions", "seconds") and isinstance(v, (int, float))
    ]
    digest = hashlib.sha256()
    for part in sorted(book.glob("*.npz")) if book.is_dir() else []:
        digest.update(f"{part.name}:{part.stat().st_size};".encode())
    ended = (folder / "policy.npz").stat().st_mtime
    files = {"model": folder / "policy.npz", "log": folder / "log.jsonl"}
    for name in ("compare.json", "real.log"):
        if (folder.parent / name).exists():
            files[name.split(".")[0]] = folder.parent / name
    run = log_training(
        uri(),
        experiment=TEACHER,
        run_name=o.name or folder.name,
        params=params,
        metrics=metrics,
        dataset=(f"push/{book.parent.name}-{book.name}", digest.hexdigest()),
        files=files,
        tags=tags("ppo-teacher"),
        history=history,
        window=(ended - float(last["seconds"]), ended),
    )
    remember(folder, run)
    print(f"{TEACHER}: {o.name or folder.name} → 실행 {run}")


def motion(o: argparse.Namespace) -> None:
    """팔 움직임 학습(`arm_motion.py`의 fit과 learn): 폴더에 motion.json(설정, 결과, 걸음마다의 숫자)과 모델 파일이 있다."""
    from horilab_learn.tracking import log_training

    folder = Path(o.folder)
    note = json.loads((folder / "motion.json").read_text(encoding="utf-8"))
    files = {f.stem: f for f in sorted(folder.iterdir()) if f.suffix in (".json", ".pt", ".npz")}
    run = log_training(
        uri(),
        experiment=MOTION,
        run_name=o.name or folder.name,
        params={**note["params"], **extra(o.param)},
        metrics=note["metrics"],
        dataset=(note["dataset"], note["digest"]),
        files=files,
        tags=tags(f"motion-{note['kind']}"),
        history=[(str(k), float(v), int(i)) for k, v, i in note["history"]],
        window=(float(note["started"]), float(note["ended"])),
    )
    remember(folder, run)
    real_inputs(folder, run)
    print(f"{MOTION}: {o.name or folder.name} → 실행 {run}")


def pull(o: argparse.Namespace) -> None:
    """당기기의 학습 (`pull_learn.py`의 값 망, `pull_fork.py`의 이득 망): 폴더에 pull.json(설정, 결과, 바퀴마다의 숫자)과 q.npz가 있다."""
    from horilab_learn.tracking import log_training

    folder = Path(o.folder)
    note = json.loads((folder / "pull.json").read_text(encoding="utf-8"))
    args = {k: v for k, v in note["args"].items() if k not in ("data", "out", "name", "track")}
    counts = {k: note[k] for k in ("tries", "real_tries", "steps") if k in note}
    run = log_training(
        uri(),
        experiment=PULL,
        run_name=o.name or folder.name,
        params={**args, **counts, **{f"end_{k}": v for k, v in note["ends"].items()}},
        metrics=note["metrics"],
        dataset=("pull/" + "+".join(Path(p).name for p in note["args"]["data"]), note["digest"]),
        files={"model": folder / "q.npz", "fit": folder / "pull.json"},
        tags=tags(note["kind"]),
        history=[(str(k), float(v), int(i)) for k, v, i in note["history"]],
        window=(float(note["started"]), float(note["ended"])),
    )
    remember(folder, run)
    real_inputs(folder, run)
    print(f"{PULL}: {o.name or folder.name} → 실행 {run}")


KINDS = {
    "value": "fit.json",
    "pull": "pull.json",
    "vla": "loss.jsonl",
    "teacher": "log.jsonl",
    "motion": "motion.json",
}
"""학습의 갈래마다, 그 학습 폴더에만 있는 파일"""


def workspace_python() -> Path:
    """MLflow가 깔린 워크스페이스 가상환경의 파이썬 (모델 실험의 가상환경에는 넣지 않는다)."""
    for root in HERE.parents:
        for file in (root / ".venv/Scripts/python.exe", root / ".venv/bin/python"):
            if file.exists():
                return file
    raise SystemExit("워크스페이스 가상환경을 못 찾았다")


def after_training(
    kind: str, folder: Path | str, name: str = "", params: dict[str, Any] | None = None
) -> str:
    """학습 코드가 끝날 때 부른다: 그 폴더의 학습을 MLflow 실행으로 올리고 실행 id를 돌려준다.

    이 가상환경에 MLflow가 없으면(SmolVLA 쪽) 워크스페이스 가상환경의 파이썬으로 이 파일을 돌린다. 못 올리면 예외로 끝난다.
    """
    argv = [kind, str(folder), *(["--name", name] if name else [])]
    for key, v in (params or {}).items():
        argv += ["--param", f"{key}={v}"]
    here = all(importlib.util.find_spec(m) for m in ("mlflow", "horilab_learn", "horilab_archive"))
    try:
        import lineage

        lineage.snapshot(Path(folder))
        if here:
            main(argv)
        else:
            subprocess.run(
                [str(workspace_python()), "-X", "utf8", str(Path(__file__).resolve()), *argv],
                check=True,
            )
    except Exception as e:
        raise SystemExit(
            f"학습은 끝났고 파일은 {folder}에 있지만 MLflow에 못 올렸다 ({type(e).__name__}: {e})."
            f" 다시 올리기: python track.py sync {folder}"
        ) from e
    return run_of(Path(folder))


def sync(o: argparse.Namespace) -> None:
    """아래 폴더를 다 뒤져, 학습 결과는 있는데 실행 id가 없는 폴더를 올린다."""
    did, failed = 0, 0
    for kind, sign in KINDS.items():
        for file in sorted(Path(o.root).rglob(sign)):
            folder = file.parent
            done = {
                "value": "q.npz",
                "pull": "q.npz",
                "vla": "result.json",
                "teacher": "policy.npz",
                "motion": "motion.json",
            }[kind]
            if (folder / MARK).exists() or not (folder / done).exists():
                continue
            try:
                main([kind, str(folder)])
                did += 1
            except Exception as e:
                failed += 1
                print(f"못 올림 {folder}: {type(e).__name__}: {e}")
    print(f"sync: 새로 올린 학습 {did}, 못 올린 학습 {failed}")
    if failed:
        raise SystemExit(1)


def table(o: argparse.Namespace) -> None:
    """바퀴마다 한 줄: 쓴 기록, 12-23 실물 밀기 여섯에 맞은 수, 트윈의 처음 보는 탑 120개에서 견준 숫자."""

    def row(name: str, s: dict[str, Any], tries: str, real: str, run: str) -> str:
        table = f"있음 (돌린 횟수 {s['turns']})" if "turns" in s else "없음"
        return (
            f"| {name} | {tries} | {real} | {table} | {s['goal_games']}/{s['games']} | {s['fell_games']}/{s['games']}"
            f" | {s['outs']} ({s['clean_outs']}) | {s['score']:+.3f} | {run[:8]} |"
        )

    print(
        "| 정책 | 배운 시도 수 | 실물 밀기 여섯 | 트윈의 돌림판 | 트윈: 선 채 둘 넘게 뺀 판 | 트윈: 떨어져 끝난 판"
        " | 트윈: 빼냄 (깨끗이) | 트윈: 시도 점수 | MLflow 실행 |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    evals = Path(o.evals)
    for name in ("rule", "always", "rule-t"):
        if (evals / name / "summary.json").exists():
            s = json.loads((evals / name / "summary.json").read_text(encoding="utf-8"))
            mark = evals / name / MARK
            run = mark.read_text(encoding="utf-8") if mark.exists() else ""
            print(row(f"견줄 규칙 {name}", s, "-", "-", run))
    fits = sorted(Path(o.fits).glob("*/fit.json"), key=lambda f: f.stat().st_mtime)
    for file in fits:
        folder = file.parent
        if not (evals / folder.name / "summary.json").exists():
            continue
        note = json.loads(file.read_text(encoding="utf-8"))
        s = json.loads((evals / folder.name / "summary.json").read_text(encoding="utf-8"))
        real = "-"
        if (folder / "real.json").exists():
            real = f"{json.loads((folder / 'real.json').read_text(encoding='utf-8'))['right']}/6"
        mark = folder / MARK
        run = mark.read_text(encoding="utf-8") if mark.exists() else "안 올라감"
        print(row(folder.name, s, str(note["tries"]), real, run))
    # 단계를 갈라 섞은 정책과 SmolVLA가 민 판: 값 망 하나의 결과가 아니라 따로 적는다
    shown = {"rule", "always", "rule-t"} | {file.parent.name for file in fits}
    for file in sorted(evals.glob("*/summary.json"), key=lambda f: f.stat().st_mtime):
        if file.parent.name in shown:
            continue
        s = json.loads(file.read_text(encoding="utf-8"))
        mark = file.parent / MARK
        run = mark.read_text(encoding="utf-8") if mark.exists() else "안 올라감"
        print(row(f"섞음 {file.parent.name}", s, "-", "-", run))


def listing(o: argparse.Namespace) -> None:
    c = client()
    for e in c.search_experiments():
        runs = c.search_runs([e.experiment_id], max_results=500)
        print(f"{e.name}: 실행 {len(runs)}")
        if e.name in (VALUE, VLA, TEACHER):
            for r in sorted(runs, key=lambda r: r.info.start_time):
                m = r.data.metrics
                when = time.strftime("%m-%d %H:%M", time.localtime(r.info.start_time / 1000))
                keys = (
                    "eval_goal_rate",
                    "eval_fell_rate",
                    "eval_score",
                    "real6_right",
                    "held_mae_mm",
                    "held_usual_mae_mm",
                    "last_reward",
                )
                shown = ", ".join(f"{k} {m[k]:.3g}" for k in keys if k in m)
                print(f"  {when} {r.info.run_name}: {shown}")


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("value")
    v.add_argument("folder")
    v.add_argument("--name", default="")
    v.add_argument("--param", action="append", default=[])
    e = sub.add_parser("eval")
    e.add_argument("folder")
    e.add_argument("eval")
    r = sub.add_parser("real")
    r.add_argument("folder")
    b = sub.add_parser("baseline")
    b.add_argument("name")
    b.add_argument("eval")
    b.add_argument("--param", action="append", default=[])
    w = sub.add_parser("vla")
    w.add_argument("folder")
    w.add_argument("--name", default="")
    w.add_argument("--param", action="append", default=[])
    w.add_argument("--weights", action="store_true", help="배운 가중치 파일도 올린다 (수백 MB)")
    t = sub.add_parser("teacher")
    t.add_argument("folder")
    t.add_argument("--name", default="")
    t.add_argument("--param", action="append", default=[])
    m = sub.add_parser("motion")
    m.add_argument("folder")
    m.add_argument("--name", default="")
    m.add_argument("--param", action="append", default=[])
    pu = sub.add_parser("pull")
    pu.add_argument("folder")
    pu.add_argument("--name", default="")
    s = sub.add_parser("sync")
    s.add_argument("root")
    sub.add_parser("list")
    tb = sub.add_parser("table")
    tb.add_argument("fits")
    tb.add_argument("evals")
    o = a.parse_args(argv)
    {
        "value": value,
        "eval": evaluated,
        "real": real,
        "baseline": baseline,
        "vla": vla,
        "teacher": teacher,
        "motion": motion,
        "pull": pull,
        "sync": sync,
        "list": listing,
        "table": table,
    }[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
