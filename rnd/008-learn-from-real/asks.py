"""사용자가 말한 요구의 목록과, 요구마다 "됐는지"를 파일에서 보는 검사 (2026-12-24).

글(문서, 메모리, 명세)에 적는 것으로는 지켜지지 않았다. 그래서 요구마다 검사를 하나 붙이고, 됨/안 됨은 이 프로그램이 모은 판·학습
폴더·실행 id 같은 파일을 보고 정한다. 사람이나 Claude가 "됐다"고 적는 칸은 없다.

    python asks.py            # 표를 찍고, build/008/asks.md와 안 된 것 목록 build/asks-open.txt를 쓴다

안 된 것 목록은 차례마다 맨 앞에 뜬다 (`.claude/settings.local.json`의 UserPromptSubmit).
새 요구는 `ASKS`에 한 줄(사용자 말 그대로)과 검사 하나로 넣는다. 프로그램으로 못 보는 요구는 `UNCHECKED`에 적어 둔다.
"""

import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "build" / "008").is_dir())
B = ROOT / "build" / "008"
MARK = "mlflow_run.txt"
Found = tuple[bool, str]


def metas(pattern: str) -> Iterator[dict[str, Any]]:
    """모은 판 조각(part-*.npz)들의 시도마다 적힌 것. 견주는 판(extract-eval)은 모으기가 아니라 보지 않는다."""
    for part in sorted(B.glob(pattern)):
        if ".tmp" in part.name or "extract-eval" in part.as_posix():
            continue
        with np.load(part) as z:
            yield from json.loads(str(z["meta"]))


def chosen_fit(folder: Path) -> str:
    """실물 판에 쓰려고 고른 값 망의 이름 (`chosen-fit.txt`). 적어 둔 것이 없으면 가장 새로 배운 값 망 가운데 견준 판이 있는 것
    (`judged`. 없으면 빈 글)."""
    chosen = folder / "chosen-fit.txt"
    if chosen.exists() and (name := chosen.read_text(encoding="utf-8").strip()):
        return name
    fits = sorted(
        folder.glob("extract-fit/*/fit.json"), key=lambda f: f.stat().st_mtime, reverse=True
    )
    return next((f.parent.name for f in fits if judged(f.parent.name, folder)), "")


def real_runs(folder: Path, old: Path) -> list[dict[str, Any]]:
    """실물 판마다 목표에 다가간 만큼: 손으로 적어 둔 옛 판들(old, `real_results.json`)과 판 뒤 명령이 장부에 적은 판들
    (`cycle.reached`). 놓은 블록 수는 탑이 선 채 놓은 것만이다."""
    rows = [{"by": "rule", **r} for r in json.loads(old.read_text(encoding="utf-8"))]
    book = folder / "real-runs.json"
    for r in json.loads(book.read_text(encoding="utf-8")) if book.exists() else []:
        if "placed" in r:
            rows.append(
                {
                    "date": Path(r["game"]).name[:19],
                    "placed": r["placed"],
                    "by": r["by"],
                }
            )
    return rows


BY = {"q": "배운 값 망", "rule": "규칙 프로그램"}


def summary(name: str) -> dict[str, Any] | None:
    file = B / "extract-eval" / name / "summary.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None


def judged(name: str, base: Path | None = None) -> list[str]:
    """값 망 name을 견준 폴더들, 새것이 앞. 폴더의 이름에는 값 망의 이름 앞뒤로 판의 꼴이 붙는다 (`tap6-<값 망>-push-sr`): 이름이 여럿
    맞으면 가장 긴 것이 그 값 망이다. base는 값 망과 견줌이 든 폴더다 (없으면 B)."""
    base = base or B
    names = [f.parent.name for f in base.glob("extract-fit/*/fit.json")]
    out = []
    files = base.glob("extract-eval/*/summary.json")
    for file in sorted(files, key=lambda f: f.stat().st_mtime, reverse=True):
        folder = file.parent.name
        of = [n for n in names if f"-{n}-" in f"-{folder}-"]
        if of and max(of, key=len) == name:
            out.append(folder)
    return out


def with_rule(name: str) -> tuple[str, str] | None:
    """값 망 name의 견줌과, 같은 탑을 같은 눈과 미는 길로 규칙이 둔 견줌 (폴더 이름). 휨이 안 읽히게 한 판(`blind-`)은 규칙이 둔 것이
    없다."""
    for folder in judged(name):
        mine = summary(folder) or {}
        rule = "rule-sr" if "-sr" in folder else "rule-t" if "turns" in mine else "rule"
        if folder.endswith("-run"):  # 손대는 차례와 당기기가 실물 판 프로그램과 같은 판
            rule = "rule-run"
        same = (summary(rule) or {}).get("games") == mine["games"]
        if same and not folder.startswith("blind-"):
            return folder, rule
    return None


def trainings() -> list[Path]:
    """학습 결과가 든 폴더들: 값 망(fit.json + q.npz), SmolVLA(result.json + loss.jsonl), 밀기 교사(policy.npz + log.jsonl)."""
    out = [f.parent for f in B.rglob("fit.json") if (f.parent / "q.npz").exists()]
    out += [f.parent for f in B.rglob("loss.jsonl") if (f.parent / "result.json").exists()]
    out += [f.parent for f in B.rglob("log.jsonl") if (f.parent / "policy.npz").exists()]
    return sorted(set(out))


def tracked() -> Found:
    folders = trainings()
    missing = [f for f in folders if not (f / MARK).exists()]
    names = ", ".join(f.name for f in missing[:4])
    return (
        bool(folders) and not missing,
        f"학습 폴더 {len(folders)}곳 가운데 MLflow 실행 id가 없는 곳 {len(missing)}"
        + (f" ({names})" if missing else ""),
    )


def turntable() -> Found:
    turned = sum(1 for m in metas("extract-*/**/part-*.npz") if m.get("quarters", 0) > 0)
    fits = []
    for file in B.glob("extract-fit/*/fit.json"):
        note = json.loads(file.read_text(encoding="utf-8"))
        if note.get("turned_tries", 0) > 0 and (file.parent / MARK).exists():
            fits.append(f"{file.parent.name}({note['turned_tries']})")
    return (
        turned > 0 and bool(fits),
        f"트윈에서 돌림판을 돌린 시도 {turned}개를 모음, 그 시도로 배운 값 망: {', '.join(fits) or '없음'}",
    )


def one_loop() -> Found:
    """다섯이 다 있어야 됨이다: (1) 값 망이 트윈에서 둔 밀기를 그림으로 써서 SmolVLA를 가르침 (2) 그 SmolVLA가 트윈 안에서 직접 밂
    (3) SmolVLA가 제 손으로 간 걸음에 값 망의 답을 붙여 SmolVLA를 다시 가르침 (4) SmolVLA가 둔 판이 값 망의 학습 기록에 듦
    (5) 실물 판의 걸음 그림에 값 망의 답을 붙여 SmolVLA를 가르침 (`vla_again.sh`). 앞의 넷은 트윈 안의 것이다: 실물 판의 그림이
    값 망의 답과 함께 SmolVLA로 가지 않으면 실물 데이터로는 값 망만 자란다."""
    by_value, relabeled = 0, set()
    for file in B.glob("vla-twin/*/*/meta.json"):
        meta = json.loads(file.read_text(encoding="utf-8"))
        by_value += meta.get("who") == "q"
        if meta.get("who") == "vla" and meta.get("labels"):
            relabeled.add(file.parent.parent.name)
    mixed, again, real = [], [], []
    for file in B.glob("vla-twin/hold-*/result.json"):
        done = json.loads(file.read_text(encoding="utf-8"))
        if done.get("learn_sim_steps", 0) > 0 and (file.parent / MARK).exists():
            mixed.append(file.parent.name)
            if relabeled & {Path(d).name for d in done.get("data", [])}:
                again.append(file.parent.name)
            # 실물 걸음의 답을 붙인 값 망의 이름 (빈 이름은 실물에서 한 대로 적은 것이라 세지 않는다)
            teachers = [x for x in done.get("real_labels", []) if x]
            if teachers and done.get("learn_real_steps", 0) > 0:
                real.append(
                    f"{file.parent.name}(답은 {', '.join(teachers)}, 실물 판 {len(done.get('real_games', []))}개"
                    f" 걸음 {done['learn_real_steps']})"
                )
    by_q = sum(
        json.loads(f.read_text(encoding="utf-8")).get("who") == "q"
        for f in B.glob("vla-real/raw/*/meta.json")
    )
    acted = sum(1 for m in metas("extract-*/**/part-*.npz") if m.get("who") == "vla")
    fed = []
    for file in B.glob("extract-fit/*/fit.json"):
        note = json.loads(file.read_text(encoding="utf-8"))
        if note.get("vla_tries", 0) > 0 and (file.parent / MARK).exists():
            fed.append(f"{file.parent.name}({note['vla_tries']})")
    return (
        by_value > 0 and bool(mixed) and acted > 0 and bool(again) and bool(fed) and bool(real),
        f"(1) 값 망이 둔 밀기 {by_value}개를 그림으로 가르친 SmolVLA 학습 {len(mixed)}개"
        f" (2) SmolVLA가 트윈 안에서 직접 민 시도 {acted}개"
        f" (3) 그 걸음에 값 망의 답을 붙여 다시 가르친 SmolVLA 학습: {', '.join(again) or '없음'}"
        f" (4) SmolVLA가 둔 판으로 배운 값 망: {', '.join(fed) or '없음'}"
        f" (5) 실물 판의 걸음 그림에 값 망의 답을 붙여 가르친 SmolVLA 학습: {', '.join(real) or '없음'}"
        f" (모아 둔 새 실물 밀기 가운데 값 망이 민 것 {by_q}개)",
    )


def cycle() -> Found:
    """셋이 다 있어야 됨이다: 트윈에서 배우고 견준 바퀴, 배운 정책이 실물에서 둔 판, 그 판의 밀기를 넣어 다시 배우고 견준 값 망.
    규칙이 둔 실물 판의 밀기만 든 학습은 돌아오는 길이 놓인 것이고, 순환이 한 바퀴 돈 것은 아니다."""
    fits = {
        f.parent.name: json.loads(f.read_text(encoding="utf-8"))
        for f in B.glob("extract-fit/*/fit.json")
    }
    rounds = sorted(name for name in fits if judged(name))
    file = B / "real-learned-runs.json"
    real = len(json.loads(file.read_text(encoding="utf-8"))) if file.exists() else 0
    with_real = sorted(n for n, note in fits.items() if note.get("real_tries", 0) > 0)
    back = sorted(n for n in rounds if fits[n].get("real_learned_tries", 0) > 0)
    return (
        len(rounds) >= 2 and real >= 1 and bool(back),
        f"트윈 안에서 배우고 견준 바퀴 {len(rounds)} ({', '.join(rounds)}), 배운 정책이 실물에서 둔 판 {real},"
        f" 실물 밀기가 학습 기록에 든 값 망: {', '.join(with_real) or '없음'},"
        f" 배운 정책이 둔 실물 판으로 다시 배우고 견준 값 망: {', '.join(back) or '없음'}",
    )


def since_used(folder: Path, used: list[dict[str, Any]]) -> dict[str, Any]:
    """실물 판의 장으로 다시 가르쳐 판에 넣은 마지막 모델을, 넣기 전에 쓰던 모델과 그 뒤의 실물 판에서 견준다. 그 판들의 장은 가르칠 때
    아직 없던 것이다. 판마다의 장과 면은 `vision_again.py score`가 묶음에 남긴 것(`score-<모델>.json`)을 같은 면끼리 짝짓는다."""
    import vision_again as va

    put = [u for u in used if u.get("experiment") == "far-view-games" and u.get("at")]
    if not put:
        return {}
    last = put[-1]
    old, new = (str(last[k]).split("@")[-1] for k in ("from", "to"))
    when = str(last["at"]).replace(" ", "_").replace(":", "-")
    one: dict[str, dict[str, Any]] = {}
    other: dict[str, dict[str, Any]] = {}
    games = 0
    for bundle in sorted(p.parent for p in folder.glob("*/index.json")):
        files = [bundle / f"score-{sha}.json" for sha in (old, new)]
        if bundle.name <= when or not all(f.exists() for f in files):
            continue
        a, b = (json.loads(f.read_text(encoding="utf-8"))["images"] for f in files)
        if not a:
            continue
        games += 1
        one |= {f"{bundle.name}/{k}": v for k, v in a.items()}
        other |= {f"{bundle.name}/{k}": v for k, v in b.items()}
    if not games:
        return {}
    only_old, only_new, p = va.paired(one, other)
    hits = [sum(sum(map(bool, v["hits"])) for v in s.values()) for s in (one, other)]
    return {
        "games": games,
        "images": len(one),
        "faces": sum(len(v["hits"]) for v in one.values()),
        "hit_old": hits[0],
        "hit_new": hits[1],
        "only_old": only_old,
        "only_new": only_new,
        "p": p,
    }


def vision() -> Found:
    """넷이 다 있어야 됨이다: (1) 실물 판의 먼 보기 장에 그린 정답 묶음 (`vision_again.py labels`) (2) 그 정답을 더해 다시 가르친 인식
    모델을 받아 견준 기록 (`take`가 쓰는 `take.json`: MLflow 실행 id가 든다) (3) 실물 판의 장으로 다시 가르친 모델이, 가르칠 때 넣지
    않은 실물 판의 장에서 그 앞에 쓰던 모델보다 정답 면을 우연 넘게(같은 면끼리 짝지은 검정 0.05 밑) 더 찾았다: 아직 판에 안 넣은
    후보는 `take.json`, 판에 넣은 모델은 넣은 뒤에 둔 판들(`since_used`)로 본다 (4) 그런 모델을 판에 넣고(`vision_again.py use`가
    쓰는 `used.json`) 둔 실물 판이 있다 (그 판의 정답 묶음에 그 판이 쓴 모델이 적힌다). 정답만 그려 둔 것, 일을 넣기만 한 것, 기록된
    장에서 더 찾기만 한 것은 됨이 아니다: 판에서 써야 로봇의 눈이 좋아진 것이다."""
    folder = B / "vision-real"
    games = images = faces = 0
    for file in sorted(folder.glob("*/index.json")):
        s = json.loads(file.read_text(encoding="utf-8"))["summary"]
        games += s["images"] > 0
        images += s["images"]
        faces += s["faces"]
    file = folder / "train.json"
    queued = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    file = folder / "take.json"
    taken = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    if queued.get("queued"):
        sent = (
            f"{queued['at']}에 넣음 (실물 판 {len(queued['games'])}개의 장을 더해 가르칠 장 {queued['train']},"
            f" 재는 장 {queued['val']})"
        )
    else:
        sent = "넣은 적 없음"
    if taken.get("mlflow_run"):
        got = (
            f"MLflow 실행 {str(taken['mlflow_run'])[:8]}, 넣지 않은 실물 판 {len(taken['tests'])}개의 먼 보기"
            f" {taken['images']}장의 정답 면 {taken['faces']}개 가운데 판에 쓰는 모델이 찾은 것 {taken['hit_base']},"
            f" 다시 가르친 모델이 찾은 것 {taken['hit_new']} (한쪽만 찾은 면 {taken['only_base']} 대"
            f" {taken['only_new']}, 우연히 이만큼 갈릴 확률 {taken['p']})"
        )
        if queued.get("dataset") != taken.get("dataset"):
            got += " | 그 뒤에 넣은 일은 아직 받아 견주지 않았다"
    else:
        got = "없음"
    more = taken.get("only_new", 0) > taken.get("only_base", 0) and taken.get("p", 1.0) < 0.05
    file = folder / "used.json"
    used = json.loads(file.read_text(encoding="utf-8")) if file.exists() else []
    later = since_used(folder, used)
    if later:
        more |= later["only_new"] > later["only_old"] and later["p"] < 0.05
        got += (
            f" | 판에 넣은 다시 가르친 모델: 넣은 뒤의 실물 판 {later['games']}개(가르칠 때 없던 장 {later['images']}장)의 정답 면"
            f" {later['faces']}개 가운데 넣기 전 모델이 찾은 것 {later['hit_old']}, 이 모델이 찾은 것 {later['hit_new']}"
            f" (한쪽만 찾은 면 {later['only_old']} 대 {later['only_new']}, 우연히 이만큼 갈릴 확률 {later['p']:.3f})"
        )
    learned = {u["to"] for u in used if u.get("experiment") == "far-view-games"}
    played = 0
    for file in sorted(folder.glob("*/index.json")):
        by = {item.get("model") for item in json.loads(file.read_text(encoding="utf-8"))["images"]}
        again = file.parent / "seen.json"
        if again.exists():
            by |= {
                r["recorded_model"] for r in json.loads(again.read_text(encoding="utf-8"))["looks"]
            }
        played += bool(by & learned)
    return (
        images > 0 and bool(taken.get("mlflow_run")) and more and played > 0,
        f"실물 판 {games}개의 먼 보기 {images}장에 그린 정답 면 {faces}개, 그 정답을 더해 인식 모델을 다시 가르치는 일:"
        f" {sent}, 받아 견준 모델: {got}, 다시 가르친 모델로 둔 실물 판 {played}",
    )


def motion() -> Found:
    """실물 팔에서 잰 것만 됨이다: 팔이 스스로 값을 해 보고 고른 판(`arm_trials.py real`)의 마지막 견주기에서, 찾은 값이 지금 값보다
    잡음 넘게 나았다. 모형 안에서 강화학습으로 배운 100 Hz 정책은 실물 팔에 보낼 길(컨트롤러의 기능)이 아직 없어 숫자로만 적는다:
    모형 안의 숫자도, 실물에서 해 보기만 한 것도 됨이 아니다."""
    models, policies, good = 0, 0, []
    for file in B.glob("motion-*/**/motion.json"):
        if not (file.parent / MARK).exists():
            continue
        note = json.loads(file.read_text(encoding="utf-8"))
        if note.get("kind") == "model":
            models += 1
        if note.get("kind") != "policy":
            continue
        policies += 1
        m = note["metrics"]
        less = [
            m[f"greedy_{k}"] <= m[f"before_{k}"]
            for k in (
                "moved_still_ticks_per_s",
                "off_still_ticks",
                "off_moving_ticks",
                "still_shake_over1",
                "moving_shake_over1",
            )
            if f"before_{k}" in m
        ]
        if len(less) == 5 and all(less):
            good.append(file.parent.name)
    file = B / "real-motion-runs.json"
    real, won = 0, 0
    for row in json.loads(file.read_text(encoding="utf-8")) if file.exists() else []:
        real += 1
        result = Path(row["session"]) / "result.json"
        check = json.loads(result.read_text(encoding="utf-8"))["check"] if result.exists() else None
        ways = [(check or {}).get(k) or {} for k in ("one", "policy")]
        won += any(w.get("beyond_noise") and w.get("mean", 0.0) > 0 for w in ways)
    return (
        won >= 1,
        f"실물 팔이 스스로 값을 해 보고 고른 판 {real} (마지막 견주기에서 지금 값보다 잡음 넘게 나아진 판 {won}),"
        f" 실물 관절 기록으로 배운 팔 응답 모형 {models}개, 그 안에서 강화학습으로 배운 100 Hz 정책 {policies}개"
        f" (모형 안에서 지금의 팔보다 벗어남·움직임·떨림이 모두 나쁘지 않은 것: {', '.join(good) or '없음'}."
        " 실물 팔에 보낼 길은 아직 없다)",
    )


def asks_real() -> Found:
    """둘이 다 있어야 됨이다: (1) 실물 판에 쓰려고 고른 값 망과 지금의 실물 기록으로 셈한 "다음 실물 판에서 얻을 것" 목록 (`wants.py`)
    (2) 그 목록을 낸 뒤 실물에서 더 들어온 종류가 있다 (청한 데이터가 돌아왔다). 목록만 있는 것은 청하는 쪽 절반이다."""
    file = B / "real-wants.json"
    if not file.exists():
        return False, "셈한 목록이 없다 (wants.py)"
    note = json.loads(file.read_text(encoding="utf-8"))
    newest = chosen_fit(B)
    tries = B / "real_tries.json"
    fresh = note["fit"] == newest and (not tries.exists() or note["made"] >= tries.stat().st_mtime)
    run = [w["what"] for w in note["wants"] if w["from"] == "run"]
    code = [w["what"] for w in note["wants"] if w["from"] == "code"]
    twin = [w["what"] for w in note["wants"] if w["from"] == "twin"]
    back = [f"{g['what']} {g['was']} → {g['now']}" for g in note.get("gained", [])]
    stale = "" if fresh else f" (지금 고른 값 망은 {newest}: 다시 셈해야 한다)"
    return (
        fresh and bool(back),
        f"{note['fit']}과 실물 밀기 걸음 {note['outside']['steps']}개로 셈함{stale}: 실물 판에서 얻을 것 {len(run)}가지"
        f" (첫째: {run[0] if run else '없음'}), 실물 판 프로그램에 없는 것 {len(code)}가지 ({', '.join(code) or '없음'}),"
        f" 트윈에 없는 것 {len(twin)}가지 ({', '.join(twin) or '없음'}),"
        f" 청한 뒤 새 실물 판에서 들어온 것: {', '.join(back) or '없음'}",
    )


def real_count(name: str) -> int:
    """그 일을 실물에서 해 본 판의 수 (판 뒤에 적는 `build/008/<name>-real-runs.json`의 줄 수. 없으면 0)."""
    file = B / f"{name}-real-runs.json"
    return len(json.loads(file.read_text(encoding="utf-8"))) if file.exists() else 0


def stacking() -> Found:
    """둘이 다 있어야 됨이다: 트윈의 쌓기 환경에서 모아 배운 시도, 실물에서 쌓아 본 판. 트윈에서 모으고 배운 것만으로는 절반이다.

    시도는 값 망이 실제로 배운 것만 센다 (`fit.json`의 tries): 견준 판과 버린 판의 조각까지 세면 부푼다."""
    learned = {
        f.parent.name: int(json.loads(f.read_text(encoding="utf-8")).get("tries", 0))
        for f in sorted(B.glob("stack-fit/*/fit.json"))
    }
    most = max(learned, key=lambda k: learned[k], default="")
    real = real_count("stack")
    return (
        bool(learned) and real > 0,
        f"쌓기를 배우는 환경(트윈)의 기록으로 배운 값 망: {', '.join(learned) or '없음'}"
        + (f" (가장 많이 배운 것: {most}, 시도 {learned[most]}개)" if most else "")
        + f", 실물에서 쌓아 본 판 {real}",
    )


def tools() -> Found:
    """둘이 다 있어야 됨이다: 트윈에서 도구를 골라 쓴 시도, 실물에서 도구를 골라 쓴 판 (실물 도구는 프린터가 돌아온 뒤에 뽑는다)."""
    n = sum(1 for m in metas("extract-*/**/part-*.npz") if "tool" in m)
    fits = sorted(f.parent.name for f in B.glob("extract-tools-fit/*/fit.json"))
    real = real_count("tools")
    return (
        n > 0 and real > 0,
        f"트윈에서 도구를 골라 쓴 시도 {n}개, 그 기록으로 배운 값 망: {', '.join(fits) or '없음'},"
        f" 실물에서 도구를 골라 쓴 판 {real}",
    )


def vla_in_twin() -> Found:
    steps = 0
    for file in B.glob("vla-twin/v*/dataset.json"):
        steps += int(json.loads(file.read_text(encoding="utf-8")).get("steps", 0))
    acted = sum(1 for m in metas("extract-*/**/part-*.npz") if m.get("who") == "vla")
    return (
        steps > 0 and acted > 0,
        f"트윈을 손목 카메라 그림으로 쓴 걸음 {steps}개, VLA가 트윈 안에서 직접 고른 시도 {acted}개",
    )


def better() -> Found:
    """둘이 다 있어야 됨이다: (1) 트윈의 처음 보는 탑에서 고른 값 망이 규칙보다 더 빼고 더 떨어뜨리지 않는다 (2) 실물에서 배운 값
    망이 둔 판이 규칙 프로그램의 가장 잘한 판보다 더 놓았다. 잣대는 실물 성공률이다 (큰 방향 1): 트윈만으로는 절반이다."""
    name = chosen_fit(B)
    if not judged(name):
        return False, "견준 값 망이 없다"
    both = with_rule(name)
    if both is None:
        return False, f"{name}을 견줄 규칙의 판이 같은 환경에 없다"
    mine, rule = (
        json.loads((B / "extract-eval" / f / "summary.json").read_text("utf-8")) for f in both
    )
    g, fell = mine["goal_games"], mine["fell_games"]
    runs = real_runs(B, HERE / "real_results.json")
    ours = [r["placed"] for r in runs if r["by"] == "q"]
    theirs = [r["placed"] for r in runs if r["by"] != "q"]
    said = f"가장 잘한 판이 탑 위에 놓은 블록 {max(ours)}개" if ours else "아직 없다"
    return (
        g > rule["goal_games"]
        and fell <= rule["fell_games"]
        and bool(ours)
        and max(ours) > max(theirs, default=0),
        f"트윈의 처음 보는 탑 {mine['games']}개: {name}은 선 채 둘 넘게 뺀 판 {g}, 떨어져 끝난 판 {fell}"
        f" / 규칙은 {rule['goal_games']}, {rule['fell_games']} | 실물: 배운 값 망이 둔 판 {len(ours)}개 ({said}),"
        f" 규칙 프로그램의 가장 잘한 판 {max(theirs, default=0)}개",
    )


def real_goal() -> Found:
    runs = real_runs(B, HERE / "real_results.json")
    top = max(runs, key=lambda r: r["placed"])
    return (
        top["placed"] >= 2,
        f"실물 판 {len(runs)}개 가운데 가장 잘한 판: 탑이 선 채 탑 위에 놓은 블록 {top['placed']}개"
        f" ({top['date']}, {BY.get(top['by'], top['by'])})",
    )


ASKS: list[tuple[str, str, Callable[[], Found]]] = [
    (
        "학습은 MLflow로 관리",
        "뭔가 모델같은것도 마구잡이로 학습하는게 아니고 mlflow 환경같은데서 관리되고 있는거지? (12-24)",
        tracked,
    ),
    ("돌림판", "이제는 돌림판도 있으니까 돌림판도 같이 넣어야 하는거 아냐? (12-24)", turntable),
    (
        "강화학습과 VLA가 한 고리",
        "강화학습 … 과 vla 가 결합해서 스스로 배우고 학습하다가 … 점점 좋아지는 구조 (12-24)",
        one_loop,
    ),
    (
        "VLA와 카메라를 시뮬레이션 안에",
        "vla 자체를 시뮬레이션 안에 넣는거지 … 그 카메라마저도 실물 카메라랑 비슷하게 시뮬레이션 안에 (12-24)",
        vla_in_twin,
    ),
    (
        "배우고 실물에서 해 보고 다시 배우는 순환",
        "시뮬레이션 학습 → 실물 테스트 → 실패 데이터 수집 → 모델 개선 → 재학습 (12-24, 사용자가 붙인 평가)",
        cycle,
    ),
    (
        "실물 데이터로 인식(비전)도 좋아지기",
        "실물데이터 모이면 다시 돌면서 점점 좋아지는 구조야? 여기에는 비전 + 강화학습 + vla 다 좋아지는 구조 맞아? (12-24)",
        vision,
    ),
    (
        "필요한 실물 데이터만 골라 청하기",
        "아 이건 진짜 실물데이터가 필요한데 싶으면 그것만 나한테 … 실물데이터좀 모아보자 이러고 실물데이터 모이면 다시 돌면서 (12-24)",
        asks_real,
    ),
    (
        "배운 것이 규칙보다 나은지 성공률로",
        "그 데이터를 시뮬레이션에 넣어 로봇이 스스로 배우게 하고, 성공률이 올랐는지로 잰다 (큰 방향 1)",
        better,
    ),
    (
        "로봇 움직임도 강화학습으로",
        "로봇 덜덜덜 떨리는거 포함해서 로봇 움직임 그것도 … 강화학습이나 vla 로 잡아달라고 (12-24)",
        motion,
    ),
    ("흩어진 블록으로 탑 쌓기", "흩어져 있는 블록에서 탑쌓기도 해야하잖아? (12-24)", stacking),
    (
        "거치대의 도구 골라 쓰기",
        "도구1, 도구2, 도구3 등등등 vla 의 판단에 따라 … 이 도구를 써야 겠다 (12-24)",
        tools,
    ),
    (
        "실물 목표 시험 1",
        "새 13층 탑에서 다섯 번 시도 안에 탑이 선 채 2개 이상을 탑 위에 놓기 (status의 목표 시험)",
        real_goal,
    ),
]

UNCHECKED = [
    "실물 결과 숫자(6번 중 3번)에 시뮬레이션을 맞추지 않는다, 어떻게 끌려오는지를 셈으로 정해 넣지 않는다",
    "보고는 정한 시각에, 하겠다고 하고 안 한 것을 맨 위에, 확인한 것만 쉬운 한국어로",
    "실패마다 지엽적인 규칙을 더하지 않는다",
]
"""프로그램으로 못 보는 요구: 이 목록은 됨/안 됨을 내지 않는다"""


def main() -> None:
    rows, open_lines = [], []
    for name, said, check in ASKS:
        try:
            ok, proof = check()
        except Exception as e:
            ok, proof = False, f"검사가 돌지 못함: {type(e).__name__}: {e}"
        rows.append(f"| {name} | {'됨' if ok else '**안 됨**'} | {proof} | {said} |")
        if not ok:
            open_lines.append(f"- {name}: {proof}")
    text = "\n".join(
        [
            "| 요구 | 됐나 | 프로그램이 파일에서 본 것 | 사용자 말 |",
            "|---|---|---|---|",
            *rows,
            "",
            "프로그램으로 못 보는 요구: " + " / ".join(UNCHECKED),
        ]
    )
    print(text)
    (B / "asks.md").write_text(text + "\n", encoding="utf-8")
    (ROOT / "build" / "asks-open.txt").write_text("\n".join(open_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
