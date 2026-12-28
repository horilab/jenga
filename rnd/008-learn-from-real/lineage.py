"""실물 시도가 어느 데이터셋 판과 어느 학습에 들어갔나 (마일스톤 M1의 ④: 데이터셋 판과 계보).

학습이 스스로 남긴 파일에서 그 학습이 실물 판에서 받아 쓴 것을 읽어, 시도 기록(`episode.py`, `ingest.py`)의 이름으로 잇는다.
짐작하지 않는다. 읽은 입력이 학습 때의 것인지를 넷으로 가른다.

    recorded   학습이 끝날 때 쓴 것을 적어 두었다 (`real_inputs.json`, `track.after_training`이 쓴다) 또는 제 기록에 판 이름이 있다
    digest     학습이 적어 둔 지문이 지금 입력 파일로 다시 나온다
    untouched  입력 파일이 학습을 시작한 뒤로 바뀌지 않았다
    changed    입력 파일이 학습 뒤에 바뀌었다: 무엇을 썼는지 확인할 수 없다 (학습이 적어 둔 수만 안다)

같은 종류의 같은 묶음은 같은 데이터셋 판이다 (jenga 0008의 "데이터의 판": 무엇을 골랐나의 목록과 그 지문).
표는 판정이 아니다: 실물 판의 기록마다 있는 것, 배움에 들어간 것, 재는 데만 쓴 것, 아무 데도 안 들어간 것을 그대로 적는다.

    python lineage.py scan <학습 폴더들의 뿌리> --episodes <시도 기록 폴더> --out <계보 폴더>
    python lineage.py show <계보 폴더> [--run <판 이름의 한 토막>]
    python lineage.py snapshot <학습 폴더>        # 그 학습이 지금 입력에서 받은 실물 판을 적어 둔다 (학습이 끝날 때)
    python lineage.py publish <계보 폴더>         # 실행마다 MLflow에 꼬리표와 쓴 것 파일을 올린다
"""

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = 1
SNAP = "real_inputs.json"
MARK = "mlflow_run.txt"

RECORDS: dict[str, tuple[str, bool]] = {
    "push_steps": ("밀기·톡 걸음", True),
    "pull_steps": ("당기기 걸음", True),
    "places": ("놓기", True),
    "step_frames": ("미는 동안의 손목 사진", True),
    "grip_frames": ("문 사진", True),
    "far_frames": ("먼 보기 사진", False),
    "joints": ("관절 기록", False),
    "video": ("영상", False),
    "tool_steps": ("도구 집기·두기 걸음", True),
    "tool_frames": ("도구를 찾는 손목 사진", True),
}
"""판 카드의 기록 종류 → (이름, 시도마다 붙는가). 시도마다 붙지 않는 것은 판 단위로 잇는다. 종류와 이름은 `episode.KINDS`와 같다
(시험이 본다. 이 파일은 SmolVLA의 가상환경에서도 불리므로 그 꾸러미를 부르지 않는다)."""

TRAINERS = {
    "value": "값 망",
    "pull": "당기기 망",
    "vla": "SmolVLA",
    "vision": "먼 보기 인식",
    "motion": "팔 모형",
}
ROLES = {"learn": "배움", "held": "재는 데만", "test": "견줄 때만"}
PROOFS = {
    "recorded": "학습이 적어 둠",
    "digest": "지문이 맞음",
    "untouched": "입력이 그대로",
    "changed": "입력이 학습 뒤에 바뀜",
}
SURE = ("recorded", "digest", "untouched")


@dataclass(frozen=True)
class Attempt:
    """시도 기록의 시도 하나에서 계보가 쓰는 것."""

    id: str
    run: str
    kind: str
    n: int | None
    layer: int
    index: int
    steps: int
    frames: int
    digest: str

    def has(self, record: str) -> bool:
        if record == "push_steps":
            return self.kind in ("tap", "push") and self.steps > 0
        if record == "pull_steps":
            return self.kind == "pull" and self.steps > 0
        if record == "places":
            return self.kind == "place"
        if record == "step_frames":
            return self.kind in ("tap", "push") and self.frames > 0
        if record == "grip_frames":
            return self.kind in ("pull", "place") and self.frames > 0
        if record == "tool_steps":
            return self.kind in ("take", "stow") and self.steps > 0
        if record == "tool_frames":
            return self.kind in ("take", "stow") and self.frames > 0
        return False


@dataclass
class Store:
    """옮겨 둔 시도 기록 (`ingest.py run`이 쓴 폴더)."""

    cards: dict[str, dict[str, Any]]
    attempts: dict[str, list[Attempt]]

    @classmethod
    def load(cls, root: Path, source: str = "real") -> "Store":
        cards: dict[str, dict[str, Any]] = {}
        attempts: dict[str, list[Attempt]] = {}
        for card in sorted((root / source).glob("*/card.json")):
            c = json.loads(card.read_text(encoding="utf-8"))
            run = str(c["run"])
            cards[run] = c
            rows: list[Attempt] = []
            file = card.with_name("episodes.jsonl")
            lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
            for line in lines:
                if not line.strip():
                    continue
                e = json.loads(line)
                steps = e.get("steps") or []
                frames = len(e.get("frames") or []) + sum(len(s.get("frames") or []) for s in steps)
                found = re.search(r"#(\d+)-(?:tap|push)$", str(e["id"]))
                n = e.get("n") if e.get("n") is not None else (found.group(1) if found else None)
                rows.append(
                    Attempt(
                        id=str(e["id"]),
                        run=run,
                        kind=str(e["kind"]),
                        n=int(n) if n is not None else None,
                        layer=int(e["layer"]),
                        index=int(e["index"]),
                        steps=len(steps),
                        frames=frames,
                        digest=hashlib.sha256(line.encode("utf-8")).hexdigest()[:16],
                    )
                )
            attempts[run] = rows
        return cls(cards, attempts)

    def run_of(self, name: str) -> str | None:
        """판 폴더의 길이나 파일 이름에서 이 기록의 판 이름 (뒤에 붙은 층 번호 같은 것은 뗀다)."""
        base = Path(name.replace("\\", "/")).name
        hits = [r for r in self.cards if base == r or base.startswith(r)]
        return max(hits, key=len) if hits else None

    def match(self, run: str, kind: str, layer: int, index: int, taken: set[str]) -> Attempt | None:
        """같은 블록의 같은 종류 시도 가운데 아직 짝짓지 않은 첫째 (걸음이 있는 것만)."""
        for a in self.attempts.get(run, []):
            if a.id in taken or a.kind != kind or (a.layer, a.index) != (layer, index):
                continue
            if a.steps == 0:
                continue
            taken.add(a.id)
            return a
        return None

    def numbered(self, run: str, n: int) -> Attempt | None:
        """판 안의 차례 번호(톡과 밀기가 같이 센다)로 찾는다."""
        for a in self.attempts.get(run, []):
            if a.n == n:
                return a
        return None

    def by_id(self) -> dict[str, Attempt]:
        return {a.id: a for rows in self.attempts.values() for a in rows}


@dataclass
class Ref:
    """학습의 입력이 가리키는 실물 기록 하나 (시도 기록의 이름으로 잇기 전의 꼴)."""

    record: str
    role: str
    game: str
    kind: str = ""
    layer: int | None = None
    index: int | None = None
    n: int | None = None


@dataclass
class Inputs:
    """학습 하나가 실물 판에서 받은 것."""

    trainer: str
    refs: list[Ref] = field(default_factory=list[Ref])
    inputs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    proof: str = "changed"
    claimed: dict[str, int] = field(default_factory=dict[str, int])
    unlinked: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    at: float = 0.0
    schema_no: int = SCHEMA

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Inputs":
        return cls(
            trainer=str(d["trainer"]),
            refs=[Ref(**r) for r in d.get("refs", [])],
            inputs=list(d.get("inputs", [])),
            proof=str(d.get("proof", "recorded")),
            claimed={str(k): int(v) for k, v in d.get("claimed", {}).items()},
            unlinked=list(d.get("unlinked", [])),
            at=float(d.get("at", 0.0)),
            schema_no=int(d.get("schema_no", SCHEMA)),
        )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parts_digest(folders: Iterable[str]) -> tuple[int, str]:
    """값 망 학습이 적는 연습 기록의 지문 (`extract_fit.digest_of`와 같은 셈: 같은지는 시험이 본다)."""
    files = [
        p
        for folder in folders
        for p in sorted(Path(folder).rglob("part-*.npz"))
        if not p.name.endswith(".tmp.npz")
    ]
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.parent.name}/{p.name}:{p.stat().st_size}\n".encode())
    return len(files), h.hexdigest()


def tries_refs(file: Path, handed: bool) -> list[Ref]:
    """실물 밀기 파일(`real_judge.py tries`가 쓴 것)의 시도들. 당기기까지 이어 적힌 시도는 당기기 걸음도 쓴 것이다."""
    out: list[Ref] = []
    for p in json.loads(file.read_text(encoding="utf-8"))["tries"]:
        game = Path(str(p["game"]).replace("\\", "/")).name
        kind = "tap" if p.get("tap") else "push"
        out.append(Ref("push_steps", "learn", game, kind, int(p["layer"]), int(p["index"])))
        if p.get("pull") and not handed:
            out.append(Ref("pull_steps", "learn", game, "pull", int(p["layer"]), int(p["index"])))
    return out


def value_inputs(folder: Path, now: bool) -> Inputs | None:
    """값 망 학습(`extract_fit.py fit`): 실물 밀기 파일 하나를 받는다 (`--real`)."""
    note = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    args = note.get("args", {})
    if not args.get("real"):
        return None
    file = Path(str(args["real"]))
    started = float(note.get("started", 0.0))
    handed = bool(args.get("handed"))
    out = Inputs("value", claimed={"push_steps": int(note.get("real_tries", 0))}, at=started)
    found: Path | None = None
    if now and file.exists():
        found, out.proof = file, "recorded"
    if found is None and not args.get("pulled"):
        parts, digest = parts_digest(str(d) for d in note.get("data", []))
        if parts == note.get("parts"):
            others = sorted(p for p in file.parent.glob(file.stem + "*.json") if p != file)
            for c in [file, *others]:
                if not c.exists():
                    continue
                if hashlib.sha256(digest.encode() + c.read_bytes()).hexdigest() == note.get(
                    "digest"
                ):
                    found, out.proof = c, "digest"
                    break
    if found is None and file.exists() and started and file.stat().st_mtime <= started:
        found, out.proof = file, "untouched"
    if found is None:
        out.inputs = [{"path": file.as_posix(), "sha256": ""}]
        return out
    out.refs = tries_refs(found, handed)
    out.inputs = [{"path": found.as_posix(), "sha256": sha256_file(found)}]
    return out


def pull_inputs(folder: Path, now: bool) -> Inputs | None:
    """당기기 망 학습(`pull_learn.py`, `pull_fork.py`): 연습 기록 폴더 가운데 실물에서 당긴 것을 옮긴 조각(`part-real.npz`)."""
    import numpy as np

    file = folder / ("pull.json" if (folder / "pull.json").exists() else "fit.json")
    note = json.loads(file.read_text(encoding="utf-8"))
    parts = [Path(str(d)) / "part-real.npz" for d in note.get("args", {}).get("data", [])]
    parts = [p for p in parts if p.exists()]
    if not parts:
        return None
    started = float(note.get("started", 0.0))
    out = Inputs("pull", claimed={"pull_steps": int(note.get("real_tries", 0))}, at=started)
    fresh = all(p.stat().st_mtime <= started for p in parts) if started else False
    if not (now or fresh):
        out.inputs = [{"path": p.as_posix(), "sha256": ""} for p in parts]
        return out
    out.proof = "recorded" if now else "untouched"
    for p in parts:
        with np.load(p, allow_pickle=True) as z:
            meta = json.loads(str(z["meta"]))
        for m in meta:
            if m.get("world") != "real":
                continue
            stem = Path(str(m["key"]).split("#")[0].replace("\\", "/")).stem
            out.refs.append(
                Ref("pull_steps", "learn", stem, "pull", int(m["layer"]), int(m["place"]))
            )
        out.inputs.append({"path": p.as_posix(), "sha256": sha256_file(p)})
    return out


_PUSHES: dict[str, list[tuple[str, str, int, float]]] = {}
"""데이터셋 폴더 → 그 안의 실물 밀기 폴더들. 학습 여럿이 같은 폴더(밀기 수천)를 쓰므로 훑기 한 번에 한 번만 읽는다"""


def real_pushes(folder: str) -> list[tuple[str, str, int, float]]:
    """데이터셋 폴더의 밀기 폴더 가운데 실물 것: (폴더 이름, 판, 판 안의 차례 번호, 적은 때)."""
    if folder not in _PUSHES:
        rows: list[tuple[str, str, int, float]] = []
        for file in sorted(Path(folder).glob("*/meta.json")):
            m = json.loads(file.read_text(encoding="utf-8"))
            found = re.match(r"(\d+)-", Path(str(m.get("tag", ""))).name)
            if m.get("source") == "sim" or "game" not in m or not found:
                continue
            rows.append(
                (file.parent.name, str(m["game"]), int(found.group(1)), file.stat().st_mtime)
            )
        _PUSHES[folder] = rows
    return _PUSHES[folder]


def vla_inputs(folder: Path, now: bool) -> Inputs | None:
    """SmolVLA 학습(`vla_fit.py fit`): 데이터셋 폴더의 밀기 폴더마다 어느 판의 몇째 시도인지가 적혀 있다 (`meta.json`)."""
    done = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    hold = done.get("hold") or []
    held = {hold} if isinstance(hold, str) else set(hold)
    ended = (folder / "result.json").stat().st_mtime
    started = ended - float(done.get("total_s", 0.0))
    out = Inputs("vla", at=started)
    newest = 0.0
    for d in done.get("data") or []:
        pushes = real_pushes(str(d))
        for name, game, n, written in pushes:
            newest = max(newest, written)
            role = "held" if name in held else "learn"
            for record in ("push_steps", "step_frames"):
                out.refs.append(Ref(record, role, game, n=n))
        index = Path(str(d)) / "dataset.json"
        if pushes and index.exists():
            out.inputs.append({"path": index.as_posix(), "sha256": sha256_file(index)})
    if not out.refs:
        return None
    learned = {r.game for r in out.refs if r.role == "learn"}
    out.claimed = {"runs": len(done.get("real_games", []))} if "real_games" in done else {}
    if now or ("real_games" in done and set(done["real_games"]) == learned):
        out.proof = "recorded"
    elif newest <= started:
        out.proof = "untouched"
    else:
        out.refs = []
    return out


def vision_inputs(folder: Path, now: bool) -> Inputs | None:
    """먼 보기 인식(`vision_again.py train`): 모델 폴더의 명세가 데이터셋 판을 적고, 그 판에 넣은 실물 판은 `train.json`에 있다.

    `train.json`은 가장 새 학습의 것 하나뿐이다: 다른 모델의 데이터셋 판은 NAS의 목록 파일에만 있어 여기서는 잇지 못한다."""
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    source = spec.get("source") or {}
    name = str(source.get("dataset", ""))
    weights = folder / str(spec.get("file", ""))
    out = Inputs("vision", at=weights.stat().st_mtime if weights.is_file() else 0.0)
    out.inputs = [{"path": name, "sha256": ""}]
    told = folder.parent.parent / "train.json"
    if told.exists():
        train = json.loads(told.read_text(encoding="utf-8"))
        if str(train.get("dataset", "")) == name and name:
            out.proof = "recorded"
            out.inputs = [{"path": name, "sha256": str(train.get("fingerprint", ""))}]
            for role, key in (("learn", "games"), ("held", "hold"), ("test", "test")):
                for game in train.get(key, []):
                    if role == "learn" and game in train.get("hold", []):
                        continue
                    out.refs.append(Ref("far_frames", role, str(game)))
            return out
    out.unlinked = [
        {"record": "far_frames", "what": name, "why": "데이터셋 판 파일이 NAS에만 있다"}
    ]
    return out


def data_folder(folder: Path, name: str) -> Path | None:
    """학습 폴더의 위쪽에서 그 이름의 재료 폴더를 찾는다 (팔 모형 학습은 재료 폴더의 이름만 적는다)."""
    for up in list(folder.parents)[:4]:
        if (up / name).is_dir():
            return up / name
    return None


def motion_inputs(folder: Path, now: bool) -> Inputs | None:
    """팔 모형(`arm_motion.py`): 판의 관절 기록을 판마다 뽑은 파일(`read`)이나 컨트롤러가 남긴 서보 기록 조각으로 배운다.

    판 이름으로 된 파일은 그 판의 관절 기록으로 잇는다 (지문은 `fit`의 셈: 재료 폴더의 파일 이름과 크기). 서보 기록 조각은 판과
    잇는 표가 아직 없어, 들어갔다고 세지 않고 못 이은 것으로 적는다."""
    note = json.loads((folder / "motion.json").read_text(encoding="utf-8"))
    params = note.get("params", {})
    name = str(note.get("dataset", ""))
    out = Inputs("motion", at=float(note.get("started", 0.0)))
    out.inputs = [{"path": name, "sha256": str(note.get("digest", ""))}]
    said = params.get("games")
    data = data_folder(folder, name.split("/")[-1]) if name.startswith("arm-motion/") else None
    if data is None:
        why = "판의 기록이 아니다" if not name.startswith("arm-motion/") else "재료 폴더가 없다"
        out.unlinked = [
            {"record": "joints", "what": name, "count": int(said or 0), "why": f"{why}: {name}"}
        ]
        return out
    files = sorted(data.glob("*.npz"))
    pieces = [x for x in files if "_serve-" in x.stem]
    if pieces:
        out.unlinked = [
            {
                "record": "joints",
                "what": name,
                "count": len(pieces),
                "why": "서보 기록 조각을 판과 잇는 표가 없다",
            }
        ]
    games = [x for x in files if x not in pieces]
    if not games:
        return out
    digest = hashlib.sha256()
    for file in files:
        digest.update(f"{file.name}:{file.stat().st_size};".encode())
    if not now and digest.hexdigest() != note.get("digest"):
        out.proof, out.claimed = "changed", {"joints": int(said or len(games))}
        return out
    out.proof = "recorded" if now else "digest"
    held = [h for h in str(params.get("hold", "")).split(",") if h]
    out.refs = [
        Ref("joints", "held" if any(h in x.stem for h in held) else "learn", game=x.stem)
        for x in games
    ]
    return out


def trainer_of(folder: Path) -> str | None:
    """학습 폴더에만 있는 파일로 학습의 갈래를 알아본다."""
    if (folder / "spec.json").exists() and (folder.parent.name == "models"):
        return "vision"
    if (folder / "motion.json").exists():
        return "motion"
    if (folder / "result.json").exists() and (folder / "loss.jsonl").exists():
        return "vla"
    if (folder / "pull.json").exists():
        return "pull"
    if (folder / "fit.json").exists():
        note = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
        args = note.get("args", {})
        if args.get("real"):
            return "value"
        if any((Path(str(d)) / "part-real.npz").exists() for d in args.get("data", [])):
            return "pull"
    return None


READERS = {
    "value": value_inputs,
    "pull": pull_inputs,
    "vla": vla_inputs,
    "vision": vision_inputs,
    "motion": motion_inputs,
}


def gather(folder: Path, now: bool = False) -> Inputs | None:
    """그 학습이 실물 판에서 받은 것. 끝날 때 적어 둔 것이 있으면 그것을 쓴다. now는 학습이 막 끝난 때다 (입력이 학습 때의 것)."""
    snap = folder / SNAP
    if snap.exists() and not now:
        return Inputs.from_json(json.loads(snap.read_text(encoding="utf-8")))
    trainer = trainer_of(folder)
    if trainer is None:
        return None
    return READERS[trainer](folder, now)


def snapshot(folder: Path) -> Inputs | None:
    """학습이 끝날 때 부른다: 지금 입력이 가리키는 실물 기록을 학습 폴더에 적어 둔다. 실물 것을 안 받은 학습은 아무것도 안 쓴다."""
    _PUSHES.clear()
    got = gather(folder, now=True)
    if got is None:
        return None
    got.proof, got.at = "recorded", got.at or time.time()
    (folder / SNAP).write_text(
        json.dumps(got.to_json(), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return got


def keep(folder: Path, got: Inputs) -> None:
    """훑으며 확인한 것을 학습 폴더에 적어 둔다 (근거는 그대로 둔다).

    학습의 입력 파일은 다음 실물 판 뒤에 다시 쓰인다. 지금 맞는 것을 남겨 두지 않으면 그 뒤로는 무엇으로 배웠는지 알 수 없다
    (12-27 밤 판을 둔 값 망이 그랬다). 확인하지 못한 학습은 적지 않는다: 나중에 그때의 사본을 찾으면 그때 이어진다."""
    if got.proof in SURE and got.refs and not (folder / SNAP).exists():
        (folder / SNAP).write_text(
            json.dumps(got.to_json(), ensure_ascii=False, indent=1), encoding="utf-8"
        )


@dataclass
class Use:
    """학습 하나가 한 종류의 실물 기록을 한 쓰임새로 쓴 것."""

    training: str
    trainer: str
    name: str
    mlflow_run: str
    at: float
    record: str
    role: str
    members: list[str]
    proof: str
    claimed: int | None = None
    unmatched: list[str] = field(default_factory=list[str])
    dataset: str = ""


def resolve(got: Inputs, store: Store) -> dict[tuple[str, str], tuple[list[str], list[str]]]:
    """가리킨 것을 시도 기록의 이름으로: (기록 종류, 쓰임새) → (찾은 이름들, 못 찾은 것들)."""
    out: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    taken: dict[tuple[str, str], set[str]] = {}
    for r in got.refs:
        members, lost = out.setdefault((r.record, r.role), ([], []))
        run = store.run_of(r.game)
        what = f"{Path(r.game.replace(chr(92), '/')).name}"
        if run is None:
            lost.append(what)
            continue
        if not RECORDS[r.record][1]:
            if run not in members:
                members.append(run)
            continue
        if r.n is not None:
            a = store.numbered(run, r.n)
            what += f" {r.n}번째"
        else:
            seen = taken.setdefault((r.record, r.role), set())
            a = store.match(run, r.kind, int(r.layer or 0), int(r.index or 0), seen)
            what += f" {r.layer}층 {int(r.index or 0):+d} {r.kind}"
        if a is None or not a.has(r.record):
            lost.append(what)
        elif a.id not in members:
            members.append(a.id)
    return out


def version_of(record: str, members: list[str], store: Store) -> dict[str, Any]:
    """데이터셋 판: 한 종류의 기록에서 고른 것의 목록과 지문 (고른 것과 그 내용이 같으면 같다)."""
    known = store.by_id()
    rows: list[dict[str, Any]] = []
    for m in sorted(members):
        if m in known:
            rows.append({"id": m, "run": known[m].run, "digest": known[m].digest})
        else:
            count = (store.cards.get(m, {}).get("records", {}).get(record) or {}).get("count", 0)
            rows.append({"id": m, "run": m, "digest": str(count)})
    body = json.dumps([(r["id"], r["digest"]) for r in rows], sort_keys=True)
    runs: dict[str, int] = {}
    for r in rows:
        runs[r["run"]] = runs.get(r["run"], 0) + 1
    return {
        "schema_no": SCHEMA,
        "name": f"real-{record.replace('_', '-')}",
        "record": record,
        "fingerprint": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "members": rows,
        "runs": runs,
    }


def training_folders(root: Path) -> list[Path]:
    """뿌리 아래에서 학습 폴더를 찾는다: MLflow 실행 표시가 있는 폴더와 인식 모델 폴더."""
    found = {p.parent for p in root.rglob(MARK)}
    found |= {p.parent for p in root.glob("**/models/*/spec.json")}
    return sorted(found)


def scan(
    root: Path, store: Store, out: Path, games: Path | None = None, archive: Path | None = None
) -> list[Use]:
    """학습 폴더를 다 읽어 쓴 것을 적고, 데이터셋 판 파일과 계보 파일을 쓴다."""
    _PUSHES.clear()
    uses: list[Use] = []
    unlinked: list[dict[str, Any]] = []
    for folder in training_folders(root):
        got = gather(folder)
        if got is None:
            continue
        keep(folder, got)
        where = folder.relative_to(root).as_posix()
        run = (
            (folder / MARK).read_text(encoding="utf-8").strip() if (folder / MARK).exists() else ""
        )
        if got.trainer == "vision":
            spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
            run = str((spec.get("source") or {}).get("mlflow_run", ""))
        for item in got.unlinked:
            unlinked.append({"training": where, "trainer": got.trainer, **item})
        found = resolve(got, store)
        if not found and got.proof == "changed":
            for record, count in got.claimed.items():
                if record in RECORDS:
                    uses.append(
                        Use(
                            where,
                            got.trainer,
                            folder.name,
                            run,
                            got.at,
                            record,
                            "learn",
                            [],
                            "changed",
                            count,
                        )
                    )
        for (record, role), (members, lost) in found.items():
            members = sorted(members)
            use = Use(
                where, got.trainer, folder.name, run, got.at, record, role, members, got.proof
            )
            use.claimed, use.unmatched = got.claimed.get(record), lost
            if members:
                version = version_of(record, members, store)
                use.dataset = f"{version['name']}@{version['fingerprint'][:12]}"
                file = out / "datasets" / version["name"] / f"{version['fingerprint'][:12]}.json"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(version, ensure_ascii=False, indent=1), encoding="utf-8")
            uses.append(use)
    out.mkdir(parents=True, exist_ok=True)
    book = {
        "schema_no": SCHEMA,
        "at": time.time(),
        "root": root.as_posix(),
        "games": games.resolve().as_posix() if games else "",
        "archive": archive.resolve().as_posix() if archive else "",
        "uses": [asdict(u) for u in uses],
        "unlinked": unlinked,
    }
    (out / "lineage.json").write_text(
        json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return uses


def have(store: Store, run: str, record: str) -> tuple[list[str], int, str]:
    """그 판에 그 종류의 기록이 있는 것: (이을 이름들, 센 수, 단위)."""
    card = (store.cards[run].get("records") or {}).get(record) or {}
    count, unit = int(card.get("count", 0)), str(card.get("unit", ""))
    if RECORDS[record][1]:
        return [a.id for a in store.attempts.get(run, []) if a.has(record)], count, unit
    return ([run] if count and not empty(store, run, record) else []), count, unit


def empty(store: Store, run: str, record: str) -> bool:
    """그 판의 그 기록에 배울 것이 없나 (카드가 쓸 수 있는 양을 0으로 적었다: 팔이 목표를 받지 않고 끝난 판의 관절 기록)."""
    card = (store.cards[run].get("records") or {}).get(record) or {}
    return card.get("usable") == 0 and int(card.get("count", 0)) > 0


def names(uses: list[Use]) -> str:
    """쓴 학습을 갈래마다: 몇 개인지와 가장 새 것의 이름."""
    by: dict[str, list[Use]] = {}
    for u in uses:
        by.setdefault(u.trainer, []).append(u)
    out: list[str] = []
    for trainer, rows in by.items():
        last = max(rows, key=lambda u: u.at)
        seen = len({u.training for u in rows})
        out.append(f"{TRAINERS[trainer]} {seen}개 (가장 새 것 {last.name})")
    return ", ".join(out)


def played(card: dict[str, Any], uses: list[Use], root: str) -> str:
    """그 판을 둔 모델과, 그 모델의 학습이 배운 실물 판 (판을 두기 전에 이미 본 판을 알아야 처음 보는 판에서 잴 수 있다)."""
    out: list[str] = []
    for m in card.get("models") or []:
        folder = Path(str(m.get("path", "")).replace("\\", "/")).parent.as_posix()
        where = folder[len(root) :].lstrip("/") if root and folder.startswith(root) else folder
        mine = [u for u in uses if u.training == where and u.role == "learn"]
        if not mine:
            out.append(f"{m.get('name', '')}")
        elif any(u.proof not in SURE for u in mine):
            said = ", ".join(f"{RECORDS[u.record][0]} {u.claimed}개" for u in mine)
            out.append(
                f"{m.get('name', '')}. 그 학습이 배운 실물 판은 확인하지 못함: {said}라고만 적혀 있다"
            )
        else:
            runs = sorted({x.split("#")[0] for u in mine for x in u.members})
            out.append(
                f"{m.get('name', '')}. 그 학습이 배운 실물 판 {len(runs)}개: " + ", ".join(runs)
            )
    return "; ".join(out)


def attempts_table(store: Store, sure: list[Use], run: str) -> list[str]:
    """시도마다: 그 시도의 기록 종류마다 배운 학습과 재는 데만 쓴 학습의 수."""
    kinds = [r for r, (_, per) in RECORDS.items() if per]
    lines = ["\n| 시도 | 블록 | 걸음 | 장 | " + " | ".join(RECORDS[r][0] for r in kinds) + " |"]
    lines.append("|---" * (4 + len(kinds)) + "|")
    for a in store.attempts.get(run, []):
        cells: list[str] = []
        for r in kinds:
            if not a.has(r):
                cells.append("")
                continue
            hit = [u for u in sure if u.record == r and a.id in u.members]
            learn = len({u.training for u in hit if u.role == "learn"})
            other = len({u.training for u in hit if u.role != "learn"})
            cells.append(
                (f"배움 {learn}" if learn else "없음") + (f", 재기 {other}" if other else "")
            )
        block = f"{a.layer}층 {a.index:+d}"
        lines.append(
            f"| {a.id.split('#')[1]} | {block} | {a.steps} | {a.frames} | "
            + " | ".join(cells)
            + " |"
        )
    return lines


@dataclass
class Count:
    """한 종류의 기록을 판들에서 센 것: 있는 판 수, 이을 이름들, 센 수와 단위, 배움에 들어간 것, 재는 데만 쓴 것."""

    runs: int
    every: set[str]
    total: int
    unit: str
    learn: set[str]
    other: set[str]

    @property
    def left(self) -> set[str]:
        """어느 학습에도 안 쓰인 것."""
        return self.every - self.learn - self.other


def counts(store: Store, uses: list[Use], only: str = "") -> dict[str, Count]:
    """기록 종류마다 센다. only를 주면 그 판만. 무엇을 썼는지 확인하지 못한 학습은 들어갔다고 세지 않는다."""
    sure = [u for u in uses if u.proof in SURE]
    out: dict[str, Count] = {}
    for record in RECORDS:
        runs, total, unit = 0, 0, ""
        every: set[str] = set()
        for run in store.cards:
            if only and run != only:
                continue
            ids, count, said = have(store, run, record)
            if count or ids:
                runs, unit = runs + 1, said or unit
                total += 0 if empty(store, run, record) else count
                every |= set(ids)
        mine = [u for u in sure if u.record == record]
        learn = {m for u in mine if u.role == "learn" for m in u.members} & every
        other = ({m for u in mine if u.role != "learn" for m in u.members} & every) - learn
        out[record] = Count(runs, every, total, unit, learn, other)
    return out


def summary(store: Store, uses: list[Use]) -> list[str]:
    """모든 판을 합쳐, 기록 종류마다: 있는 것, 배움에 들어간 것, 재는 데만 쓴 것, 어디에도 안 들어간 것. 그 아래에 학습의 수."""
    lines = ["### 한눈에: 실물 기록이 배움에 들어간 만큼", ""]
    lines.append(
        "| 기록 | 있는 판 | 있는 것 | 배움에 들어간 것 | 재는 데만 쓴 것 | 어디에도 안 들어간 것 |"
    )
    lines.append("|---|---|---|---|---|---|")
    for record, c in counts(store, uses).items():
        label, per_attempt = RECORDS[record]
        what = "시도" if per_attempt else "판"
        lines.append(
            f"| {label} | {c.runs} | {what} {len(c.every)} ({c.total}{c.unit}) | {len(c.learn)} | {len(c.other)} | {len(c.left)} |"
        )
    by: dict[str, dict[str, set[str]]] = {}
    for u in uses:
        by.setdefault(u.trainer, {}).setdefault(u.proof, set()).add(u.training)
    lines.append("")
    for record, (label, _) in RECORDS.items():
        none = sorted(run for run in store.cards if empty(store, run, record))
        if none:
            lines.append(
                f"- {label}: 팔이 목표를 받은 줄이 없어 배울 것이 없는 판 {len(none)}개 ({few(none)})"
            )
    for trainer, proofs in by.items():
        said = ", ".join(f"{PROOFS[p]} {len(v)}" for p, v in sorted(proofs.items()))
        lines.append(
            f"- 실물 기록을 받은 {TRAINERS[trainer]} 학습 {sum(len(v) for v in proofs.values())}개 ({said})"
        )
    return lines


def few(names: list[str], most: int = 4) -> str:
    """이름 몇 개만: 줄이 길어지지 않게."""
    return ", ".join(names[:most]) + (f" 등 {len(names)}개" if len(names) > most else "")


def gaps(
    store: Store, book: dict[str, Any], games: Path | None = None, archive: Path | None = None
) -> list[str]:
    """빠진 것을 몇 줄로: 어느 학습에도 안 쓰인 기록, 가장 새 판의 것, 무엇으로 배웠는지 확인하지 못한 학습, 판과 잇지 못한 학습,
    시도 기록으로 안 옮긴 판 폴더, NAS 목록에 없는 판. 매 차례 맨 위에 붙는 글이라 줄 수를 여덟 안으로 둔다."""
    uses = [Use(**u) for u in book["uses"]]
    when = time.strftime("%m-%d %H:%M", time.localtime(float(book.get("at", 0.0))))
    lines = [
        f"[실물 기록의 빈칸: {when}에 훑음 (lineage.py scan), 옮긴 실물 판 {len(store.cards)}개]"
    ]

    def said(c: dict[str, Count]) -> tuple[list[str], list[str]]:
        left: list[str] = []
        full: list[str] = []
        for record, (label, per_attempt) in RECORDS.items():
            x, what = c[record], "시도" if per_attempt else "판"
            if x.left:
                left.append(f"{label} {len(x.left)}/{len(x.every)}{what}")
            elif x.every:
                full.append(f"{label} {len(x.every)}{what}")
        return left, full

    left, _ = said(counts(store, uses))
    lines.append(
        "- 어느 학습에도 안 쓰인 기록 (안 쓰인 것/있는 것): " + (", ".join(left) or "없음")
    )
    if store.cards:
        newest = max(store.cards)
        left, full = said(counts(store, uses, newest))
        lines.append(
            f"- 가장 새 판 {newest}에서 안 쓰인 것: "
            + (", ".join(left) or "없음")
            + (f". 다 쓰인 것: {', '.join(full)}" if full else "")
        )
    lost = sorted({u.training for u in uses if u.proof == "changed"})
    if lost:
        root = str(book.get("root", ""))
        played_with: list[str] = []
        for card in store.cards.values():
            for m in card.get("models") or []:
                folder = Path(str(m.get("path", "")).replace("\\", "/")).parent.as_posix()
                where = folder[len(root) :].lstrip("/") if root and folder.startswith(root) else ""
                if where in lost and Path(where).name not in played_with:
                    played_with.append(Path(where).name)
        lines.append(
            f"- 무엇으로 배웠는지 확인하지 못한 학습 {len(lost)}개: "
            + ", ".join(Path(x).name for x in lost)
            + (f" (실물 판을 둔 모델: {', '.join(played_with)})" if played_with else "")
        )
    apart: dict[str, set[str]] = {}
    for item in book.get("unlinked") or []:
        apart.setdefault(str(item["trainer"]), set()).add(str(item["training"]))
    if apart:
        lines.append(
            f"- 판과 잇지 못한 학습 {sum(len(v) for v in apart.values())}개: "
            + ", ".join(f"{TRAINERS[t]} {len(v)}" for t, v in apart.items())
        )
    missing = sorted({x for u in uses for x in u.unmatched})
    if missing:
        lines.append(
            f"- 학습의 입력에는 있는데 시도 기록에서 못 찾은 것 {len(missing)}개: {few(missing)}"
        )
    games = games or (Path(str(book["games"])) if book.get("games") else None)
    # 기록이 하나도 없는 판(띄우자마자 끝나 빈 폴더만 남은 것)은 빈칸으로 세지 않는다
    local = {
        run
        for run, card in store.cards.items()
        if any(int((r or {}).get("count", 0)) for r in (card.get("records") or {}).values())
    }
    if games is not None and games.is_dir():
        folders = sorted(p.name for p in games.glob("*_real-*") if p.is_dir() and any(p.iterdir()))
        new = [x for x in folders if x not in store.cards]
        if new:
            lines.append(f"- 시도 기록으로 안 옮긴 실물 판 폴더 {len(new)}개: {few(new)}")
        local |= set(folders)
    archive = archive or (Path(str(book["archive"])) if book.get("archive") else None)
    if archive is not None and archive.exists():
        text = archive.read_text(encoding="utf-8", errors="replace")
        off = sorted(x for x in local if x not in text)
        at = time.strftime("%m-%d %H:%M", time.localtime(archive.stat().st_mtime))
        if off:
            lines.append(f"- NAS 목록에 없는 판 {len(off)}개: {few(off)} (목록은 {at}에 읽음)")
    return lines


def table(store: Store, book: dict[str, Any], only: str = "") -> list[str]:
    """판마다, 기록 종류마다: 있는 것, 배움에 들어간 것, 재는 데만 쓴 것, 쓴 학습. 끝에 아무 데도 안 들어간 것과 확인 못 한 학습."""
    uses = [Use(**u) for u in book["uses"]]
    sure = [u for u in uses if u.proof in SURE]
    lines: list[str] = [] if only else summary(store, uses)
    empty: dict[str, list[str]] = {}
    for run in sorted(store.cards):
        if only and only not in run:
            continue
        rows: list[str] = []
        for record, (label, per_attempt) in RECORDS.items():
            ids, count, unit = have(store, run, record)
            if not count and not ids:
                continue
            mine = set(ids)
            learn = [
                u
                for u in sure
                if u.record == record and u.role == "learn" and mine & set(u.members)
            ]
            other = [
                u
                for u in sure
                if u.record == record and u.role != "learn" and mine & set(u.members)
            ]
            in_learn = {m for u in learn for m in u.members} & mine
            in_other = ({m for u in other for m in u.members} & mine) - in_learn
            whole = f"시도 {len(ids)} ({count}{unit})" if per_attempt else f"{count}{unit}"
            if per_attempt:
                a, b = f"{len(in_learn)}/{len(ids)}", f"{len(in_other)}/{len(ids)}"
            else:
                a, b = ("들어감" if in_learn else "-"), ("씀" if in_other else "-")
            if not in_learn:
                empty.setdefault(label, []).append(run)
            rows.append(f"| {label} | {whole} | {a} | {b} | {names(learn + other) or '없음'} |")
        if rows:
            who = played(store.cards[run], uses, str(book.get("root", "")))
            lines.append(f"\n### {run}")
            if who:
                lines.append(f"\n둔 모델: {who}")
            lines.append("\n| 기록 | 있는 것 | 배움에 들어간 것 | 재는 데만 쓴 것 | 쓴 학습 |")
            lines.append("|---|---|---|---|---|")
            lines.extend(rows)
            if only:
                lines.extend(attempts_table(store, sure, run))
    if not only:
        lines.append("\n### 배움에 하나도 안 들어간 기록 (판 수)")
        for label, runs in empty.items():
            lines.append(f"- {label}: {len(runs)}판")
        lost = [u for u in uses if u.proof == "changed"]
        if lost:
            lines.append("\n### 무엇을 썼는지 확인하지 못한 학습 (입력 파일이 학습 뒤에 바뀌었다)")
            for u in sorted(lost, key=lambda u: u.training):
                lines.append(
                    f"- {TRAINERS[u.trainer]} `{u.training}`: {RECORDS[u.record][0]} {u.claimed}개를 썼다고 적혀 있다"
                )
        if book.get("unlinked"):
            lines.append("\n### 판과 잇지 못한 학습")
            for item in book["unlinked"]:
                lines.append(
                    f"- {TRAINERS[item['trainer']]} `{item['training']}`: {item['what']} ({item['why']})"
                )
        missing = sorted({x for u in uses for x in u.unmatched})
        if missing:
            lines.append("\n### 학습의 입력에는 있는데 시도 기록에서 못 찾은 것")
            lines.extend(f"- {x}" for x in missing)
    return lines


def publish(out: Path, root: Path) -> int:
    """실행마다 MLflow에 적는다: 배운 실물 판, 기록 종류마다의 데이터셋 판, 쓴 것 파일. 올린 실행 수를 돌려준다."""
    import track

    book = json.loads((out / "lineage.json").read_text(encoding="utf-8"))
    by: dict[str, list[dict[str, Any]]] = {}
    for u in book["uses"]:
        if u["mlflow_run"]:
            by.setdefault(u["mlflow_run"], []).append(u)
    c = track.client()
    for run, rows in by.items():
        runs = sorted({m.split("#")[0] for u in rows if u["role"] == "learn" for m in u["members"]})
        c.set_tag(run, "real_runs", ",".join(runs))
        c.set_tag(run, "real_proof", ",".join(sorted({u["proof"] for u in rows})))
        for u in rows:
            if u["dataset"]:
                c.set_tag(run, f"data.{u['record']}.{u['role']}", u["dataset"])
        file = out / "uses" / f"{run}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        c.log_artifact(run, str(file), "lineage")
        snap = root / rows[0]["training"] / SNAP
        if snap.exists():
            c.log_artifact(run, str(snap), "lineage")
    return len(by)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("root", type=Path)
    s.add_argument("--episodes", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument(
        "--games", type=Path, help="실물 판 폴더들이 있는 곳: 시도 기록으로 안 옮긴 판을 알린다"
    )
    s.add_argument(
        "--archive",
        type=Path,
        help="NAS 목록을 적어 둔 파일 (`python -m horilab_archive list`의 출력)",
    )
    g = sub.add_parser("gaps")
    g.add_argument("out", type=Path)
    g.add_argument("--games", type=Path)
    g.add_argument("--archive", type=Path)
    w = sub.add_parser("show")
    w.add_argument("out", type=Path)
    w.add_argument("--episodes", type=Path)
    w.add_argument("--run", default="")
    n = sub.add_parser("snapshot")
    n.add_argument("folder", type=Path)
    u = sub.add_parser("publish")
    u.add_argument("out", type=Path)
    o = p.parse_args(argv)
    if o.cmd == "snapshot":
        got = snapshot(o.folder)
        print(
            f"{o.folder.name}: "
            + (f"실물 기록 {len(got.refs)}개를 적어 둠" if got else "실물 것을 받지 않은 학습")
        )
        return
    if o.cmd == "publish":
        book = json.loads((o.out / "lineage.json").read_text(encoding="utf-8"))
        print(f"MLflow 실행 {publish(o.out, Path(book['root']))}개에 적음")
        return
    if o.cmd == "scan":
        store = Store.load(o.episodes)
        began = time.time()
        uses = scan(o.root, store, o.out, o.games, o.archive)
        (o.out / "episodes.txt").write_text(o.episodes.resolve().as_posix(), encoding="utf-8")
        print(
            f"학습 {len({u.training for u in uses})}개가 실물 기록을 받았다"
            f" (쓴 것 {len(uses)}줄, {time.time() - began:.1f}초) → {o.out}"
        )
    episodes = getattr(o, "episodes", None) or Path(
        (o.out / "episodes.txt").read_text(encoding="utf-8").strip()
    )
    store = Store.load(episodes)
    book = json.loads((o.out / "lineage.json").read_text(encoding="utf-8"))
    if o.cmd in ("scan", "gaps"):
        short = "\n".join(gaps(store, book, getattr(o, "games", None), getattr(o, "archive", None)))
        (o.out / "gaps.txt").write_text(short + "\n", encoding="utf-8")
        if o.cmd == "gaps":
            sys.stdout.write(short + "\n")
            return
    lines = table(store, book, getattr(o, "run", ""))
    if o.cmd == "scan":
        (o.out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
