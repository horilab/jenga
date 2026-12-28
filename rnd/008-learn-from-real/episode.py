"""한 꼴의 시도 기록 (갈래 008, 2026-12-28): 실물 판과 트윈이 같은 타입으로 남기는 "판 → 시도 → 걸음".

사용자가 정한 뜻 (12-28): 실물 시험은 채점하는 자리가 아니라, 실물에서만 얻는 데이터를 가져와 학습과 AI를 더 낫게 하는 자리다.
지금까지 실물 기록은 꼴이 넷이었다 (판 프로그램의 `tool/steps.jsonl`·`pulls.jsonl`과 글,
값 망용 `real_tries.json`, VLA용 png + npz, 트윈의 npz 조각). 쓰는 쪽마다 제 변환기로 읽어, 어느 기록이 어디에 쓰였는지와 무엇이
빠졌는지를 한 곳에서 볼 수 없었다. 여기가 그 한 곳이다.

- 판 하나 = `RunCard` 하나 + `Episode` 여럿이다. 시도(`Episode`)는 블록 하나에 한 일의 한 묶음이다: 톡, 밀기, 당기기(한 번 문
  것), 놓기. 걸음(`Step`)은 그 안에서 한 번 움직이고 본 것이다.
- 걸음마다 넷을 적는다: 한 것(`Did`: 시킨 양과 실제로 간 양), 읽은 것(`read`와 면마다 간 양 `faces`), 고른 것과 까닭(`Chose`: 판정,
  고른 손짓, 쓴 모델, 손짓마다의 값), 그때 받은 장(`Frame`: 판 폴더 안의 파일 이름). 시도에는 그때 믿던 탑(`Belief`)이 붙는다.
- 사실만 적는다. 예상(트윈의 띠, 값 망의 값, VLA의 답)과 채점은 여기에 넣지 않고 시도의 `id`와 걸음 번호로 따로 붙인다: 기록은
  한 번 쓰면 바뀌지 않고, 예상은 트윈과 모델이 바뀔 때마다 다시 나온다.
- 장과 관절 기록 같은 큰 것은 옮기지 않고 판 폴더 안의 자리로 가리킨다. 판 폴더는 NAS에 통째로 있다 (0008의 2).
- 읽은 것의 칸 이름은 `READS`에 뜻과 함께 적는다. 거기에 없는 칸이 실물 기록에서 나오면 버리지 않고 그대로 싣되, 옮긴 쪽이
  "문서에 없는 칸"으로 알린다 (판 프로그램이 새 숫자를 적기 시작한 것이다).

파일: `<데이터셋>/<real|twin>/<판>/card.json`과 `episodes.jsonl`(시도 하나에 한 줄). 지문은 두 파일의 내용으로 낸다.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from horilab_msgs import Message

SCHEMA = 1
"""이 꼴의 판 번호. 칸을 바꾸면 올리고, 읽는 쪽은 모르는 번호를 받지 않는다."""

Source = Literal["real", "twin"]
Kind = Literal["tap", "push", "pull", "place", "take", "stow"]
"""시도의 종류: 톡(닿은 뒤 두 걸음만 밀어 보기), 밀기, 당기기(블록을 한 번 물어 당긴 것), 놓기, 도구 집기(통 위에 걸쳐 둔 도구를
찾아 무는 것), 도구 두기(쥔 도구를 통에 도로 걸치는 것). 도구 집기와 두기는 탑과 상관없는 시도라 블록 칸은 0이고 믿던 탑이 없다"""
Action = Literal[
    "push",
    "grip",
    "pull",
    "back",
    "lower",
    "raise",
    "turn",
    "leave",
    "release",
    "place",
    "look",
    "insert",
    "other",
]
"""걸음의 손짓: 밀기, 물기, 당기기, 도로 넣기, 손 낮추기, 손 높이기, 손 돌리기(문 블록의 기울기 맞추기), 그만두기, 놓고 물러나기,
탑 위에 놓기, 보기(한 자리에 서서 찍어 도구를 찾은 것), 넣기(손가락을 도구의 홈에 넣은 것). other는 판 프로그램이 새로 적기 시작한
줄이거나 손짓이 아닌 줄이다 (`Step.extra`의 what에 그 이름이 있다)"""

READS: dict[str, str] = {
    # 밀기·톡 (갈래 007 `tower_feel.PushStep`)
    "flex_mm": "도구(밀대)의 휨: 블록이 버티는 힘의 눈금",
    "block_mm": "민 블록의 끝면이 탑에 견줘 간 양 (밀기는 그 시도의 처음부터)",
    "above_mm": "위층이 간 양",
    "beside_mm": "같은 층 옆 블록이 간 양",
    "base_mm": "기준으로 삼은 면(가만히 있어야 할 층)이 간 양",
    "below_mm": "바로 아래층이 간 양",
    "load_percent": "지킴이가 본 서보 부하의 변화 (안 재면 없다)",
    # 물기와 당기기 (갈래 007 `tower_grip`의 `tool/pulls.jsonl`. 걸음마다 그 걸음 앞뒤의 장 둘을 견줘 읽는다)
    "run_mm": "이 걸음에 팔이 당기는 쪽으로 간 길이",
    "upper_mm": "이 걸음에 위층이 따라온 길이 (잘 읽힌 끝면들의 가운데 값, 둘뿐이면 덜 온 쪽)",
    "lower_mm": "이 걸음에 아래층이 따라온 길이",
    "most_mm": "이 걸음에 위층에서 가장 많이 따라온 블록",
    "seen": "이 걸음에 잘 읽힌 위층 끝면의 수",
    "raised_mm": "이 걸음에 손이 탑에 견주어 올라간 양",
    "rise_mm": "문 블록이 탑에 놓여 있던 높이에서 뜬 양 (문 뒤로의 합)",
    "inside_mm": "물 때 블록이 탑 안에 남아 있던 길이",
    "total_mm": "물 때 블록이 제자리에서 나와 있던 길이",
    "turned_deg": "물 때 블록이 제 길이 방향에서 돌아 있던 각",
    "tilt_deg": "문 블록의 나온 끝이 들린 각 (못 읽으면 null)",
    "rolled_deg": "문 뒤로 손을 돌린 각의 합",
    "rolled_step_deg": "이 걸음에 손을 돌린 각",
    "tries": "이 물기에서 도로 넣고 다시 당긴 횟수",
    "low_step_mm": "이 걸음에 손을 낮춘 양 (높였으면 음수. 그때까지의 합은 `Did.low_mm`)",
    "tried": "빼기 전의 연습에서 해 본 손짓의 수 (연습을 마친 줄)",
    "drift_mm": "연습을 마쳤을 때 위층이 제자리에서 벗어나 있던 양 (연습을 마친 줄)",
    # 놓기 (글 기록에서 되읽은 것)
    "along_mm": "놓은 자리가 탑에서 길이 쪽으로 벗어난 양",
    "side_mm": "놓은 자리가 옆으로 벗어난 양",
    "room_mm": "놓을 때 남은 여유",
    # 통 위의 도구 집기와 두기 (갈래 007 `tool_stand`의 `tool/stand.jsonl`)
    "points": "도구를 찾는 데 쓴 깊이 점의 수",
    "found": "그 장에서 도구를 찾았나 (1 찾음, 0 못 찾음)",
    "tool_tilt_deg": "찾은 도구의 머리가 기운 각",
    "tool_yaw_deg": "찾은 도구가 책상 위에서 돌아 있는 각",
    "rms_mm": "찾은 도구의 머리 윗면에 맞춘 평면에서 점들이 벗어난 양",
    "slot": "손가락을 넣을 홈이 읽힌 몫 (0 ~ 1)",
    "deep_mm": "손가락을 홈에 넣은 깊이 (머리 윗면 밑으로)",
    "short_mm": "도구를 둘 때 둘 자리의 위에서 멈춘 높이",
}
"""걸음의 `read`에 쓰는 칸 이름과 뜻. 단위는 이름 끝에 있다. 못 읽은 값은 null이다."""


class Frame(Message):
    """걸음이나 시도에 딸린 장 하나. 파일 이름은 판 폴더의 `camera/<카메라>/` 안의 것이다."""

    tag: str
    """판 프로그램이 그 장을 청하며 붙인 꼬리표 (`tool/09-07+0/40`, `tool/grip/07+0-당김03`, `jenga/보기/둘레/03/whole` …)"""
    captured_s: float
    """찍은 시각 [s, 1970년부터]"""
    color: str | None = None
    depth: str | None = None
    infrared: str | None = None
    """왼쪽 눈의 그림 (D405는 이 눈도 컬러다): 깊이와 같은 격자다"""
    exposure_us: float | None = None
    camera: str = "wrist"


class Did(Message):
    """걸음에서 한 것: 시킨 양과 실제로 간 양."""

    action: Action
    sent_mm: float | None = None
    """시킨 자리. 밀기는 믿는 끝면에서의 깊이(−3에서 떠난다), 당기기는 문 자리에서 당긴 양"""
    step_mm: float | None = None
    """이 걸음에 더 보낸 양 (앞 걸음의 시킨 자리와의 차)"""
    went_mm: float | None = None
    """팔 셈(읽은 관절 각)으로 실제로 간 자리"""
    low_mm: float | None = None
    """당기기: 그때까지 손을 낮춘 양의 합 (높였으면 음수)"""
    width_mm: float | None = None
    """물기: 오므린 손가락 폭"""


class Chose(Message):
    """걸음 뒤에 고른 것과 그 까닭."""

    by: Literal["q", "rule", "program", "person"]
    """고른 쪽: 배운 값 망, 규칙(`tower_feel.Judge`), 정해진 차례(톡의 걸음 수, 당기기 프로그램), 사람이나 곁"""
    verdict: str
    """판정의 이름. 밀기: go, out, dragged, tapped, slid, missed, blind …. 당기기: "", all(통째로 끌려온다), one(한 블록만)"""
    pick: int | None = None
    """값 망이 고른 손짓의 번호 (`extract.ACTIONS`의 차례). 규칙이 골랐으면 없다"""
    why: str = ""
    model: str | None = None
    """고른 모델: `RunCard.models`의 열쇠"""
    values: list[float] | None = None
    """손짓마다의 값 (고른 것과 안 고른 것 모두). 판 프로그램이 남기지 않아, 옮길 때 그 판의 모델 파일로 다시 셈한 것이다"""
    mask: int | None = None
    """그 걸음에서 고를 수 있던 손짓 (비트)"""


class Step(Message):
    """걸음 하나."""

    k: Annotated[int, Field(ge=0)]
    """시도 안의 차례 (판 프로그램이 센 번호. 밀기는 1부터)"""
    t_s: float | None = None
    """판 프로그램의 시계 [s] (도구 프로그램이 뜬 때부터)"""
    at_ms: int | None = None
    """벽시계 [ms]: 그 걸음의 마지막 장을 찍은 때. 장이 없으면 시계 차로 셈한 것이다"""
    did: Did
    read: dict[str, float | None] = Field(default_factory=dict)
    """읽은 것 (`READS`의 칸)"""
    faces: dict[str, float | None] = Field(default_factory=dict)
    """면마다 간 양 [mm]: "층/칸" → 그 블록 면의 움직임 (밀기는 깊이로, 당기기는 끝면 무늬로 읽는다)"""
    tripped: bool | None = None
    """지킴이가 섰나 (부하 변화가 한계를 넘었다)"""
    chose: Chose | None = None
    frames: list[Frame] = Field(default_factory=list)
    """이 걸음에 받은 장들 (찍은 차례. 여럿이면 마지막이 움직임을 정하기 바로 앞이다)"""
    truth: dict[str, float] | None = None
    """트윈만: 그 걸음의 참값 (`extract.COLS`)"""
    extra: dict[str, Any] = Field(default_factory=dict)
    """판 프로그램의 줄에 있던, 위의 칸에 들지 않는 것 (숫자가 아닌 것). 버리지 않고 그대로 둔다"""


class Belief(Message):
    """그때 믿던 탑: 판 프로그램이 장면에 넣어 둔 블록들의 자리."""

    at_ms: int
    """이 믿음을 장면에 넣은 때"""
    age_s: float
    """시도를 시작할 때 이 믿음이 얼마나 묵었나. 밀대로 미는 동안 고친 믿음은 판 프로그램이 남기지 않는다"""
    boxes: dict[str, list[float]]
    """ "층/칸" → 블록 가운데의 자세 [x, y, z mm, 사원수 x, y, z, w] (셀 좌표)"""


class Episode(Message):
    """시도 하나: 블록 하나에 한 일의 한 묶음."""

    id: str
    """`<판>#<번호>-<종류>` (톡·밀기), `<판>#<종류>-<층><칸>-<그 블록에서 몇 번째>` (당기기·놓기), `<판>#<종류>-<그 판에서 몇 번째>`
    (도구 집기·두기)"""
    run: str
    source: Source
    kind: Kind
    n: int | None = None
    """판 프로그램이 센 시도 번호 (장 꼬리표의 NN). 당기기와 놓기에는 없다"""
    layer: int
    index: int
    sign: int | None = None
    """미는 쪽"""
    t0_s: float | None = None
    t1_s: float | None = None
    """첫 걸음과 마지막 걸음의 때 (판 프로그램의 시계)"""
    steps: list[Step] = Field(default_factory=list)
    end: str = ""
    """끝. 톡·밀기는 마지막 판정(tapped, out, dragged, blocked, no_pose …), 당기기는 out(뺐다)·left(두었다)·missed(못 물었거나
    놓쳤다)·fell(탑이 무너졌다)·""(기록에 없다), 놓기는 placed·dropped·not-placed, 도구 집기는 picked·failed, 도구 두기는
    stowed·failed (끝을 적은 줄이 없으면 "")"""
    how: str = ""
    """끝의 풀이 (판 프로그램의 말)"""
    measured: dict[str, Any] = Field(default_factory=dict)
    """시도에서 잰 것: 가까이서 잰 어긋남, 옮겨 겨눈 양, 영점의 흔들림, 닿은 자리, 톡이 그친 자리의 값 …"""
    belief: Belief | None = None
    frames: list[Frame] = Field(default_factory=list)
    """걸음에 붙지 않은, 이 시도에 딸린 장 (영점, 끝 장, 문 사진, 놓기 앞뒤)"""
    follows: str | None = None
    """당기기·놓기: 같은 블록을 앞서 민 시도의 id (다른 판일 수 있다)"""


class Model(Message):
    """판이 쓴 모델 하나."""

    role: str
    """맡은 일: push(밀기·톡의 판단), pull(당기기), seg(먼 보기 인식) …"""
    name: str
    """사람이 부르는 이름 (값 망은 폴더 이름: v7)"""
    sha256: str | None = None
    """판 폴더에 남은 그 모델 파일 사본의 지문. 사본이 없으면 없다"""
    path: str = ""
    """판이 읽은 자리 (그때의 PC 경로)"""
    file: str = ""
    """판 폴더 안의 사본"""


class Record(Message):
    """판이 남긴 기록의 한 종류와 그 양."""

    count: int
    """개수 (걸음, 장, 시도). 관절 기록과 영상은 메시지 수"""
    unit: str
    seconds: float | None = None
    mb: float | None = None
    where: str = ""
    """판 폴더 안의 자리"""
    usable: int | None = None
    """그 가운데 배움에 쓸 수 있는 것. 관절 기록은 팔이 목표를 받은 줄(목표 각과 읽은 각이 함께 있는 메시지)의 수다: 0이면 그 판의
    관절 기록에는 배울 것이 없다. 따로 세지 않는 종류는 None"""


class RunCard(Message):
    """판 하나의 표지: 무엇으로 돌았고, 무엇이 남았고, 무엇이 빠졌나."""

    schema_no: int = SCHEMA
    run: str
    source: Source
    started: str
    """판을 띄운 때 (ISO 8601)"""
    ended: str = ""
    """끝난 방식 (`game.json`의 ended)"""
    commits: dict[str, str] = Field(default_factory=dict)
    models: list[Model] = Field(default_factory=list)
    tower: str = ""
    """탑의 이름: 그 탑을 새로 쌓고 처음 띄운 판의 이름. 탑이 선 채로 이어 간 판들은 같은 이름을 쓴다 (숨은 값이 이어진다)"""
    fresh: bool | None = None
    """새로 쌓은 탑으로 시작했나 (판 폴더의 표시 `fresh`, `go`). 표시가 없으면 모른다"""
    clock_gap_s: float | None = None
    """벽시계 − 판 프로그램의 시계. 걸음 기록과 장의 찍은 때를 잇는다"""
    result: dict[str, Any] = Field(default_factory=dict)
    """판 프로그램이 낸 결과 (시도 수, 톡 수, 민·뺀·놓은 블록, 말썽)"""
    fell: dict[str, Any] = Field(default_factory=dict)
    """탑이 무너졌나, 그때 손대던 블록과 하던 일"""
    asked: list[dict[str, Any]] = Field(default_factory=list)
    """곁에 물은 것과 답 (given이면 사람이나 곁이 정해 준 것이다)"""
    records: dict[str, Record] = Field(default_factory=dict)
    """남은 기록의 종류와 양 (`KINDS`)"""
    checks: dict[str, Any] = Field(default_factory=dict)
    """옮기며 대 본 것: 판이 쓴 값 망의 사본으로 다시 셈한 값이 고르는 손짓이 판의 기록과 같은 걸음 수(picks_same / picks), 톡의 값이
    요약에 적힌 값과 같은 수(taps_same / taps)"""
    problems: list[str] = Field(default_factory=list)
    """옮기며 못 읽었거나 빠진 것. 비어 있어야 다 옮긴 것이다"""
    episodes: int = 0
    steps: int = 0


KINDS: dict[str, str] = {
    "push_steps": "밀기·톡 걸음",
    "pull_steps": "당기기 걸음",
    "places": "놓기",
    "step_frames": "미는 동안의 손목 사진",
    "grip_frames": "문 사진",
    "far_frames": "먼 보기 사진",
    "joints": "관절 기록",
    "video": "영상",
    "tool_steps": "도구 집기·두기 걸음",
    "tool_frames": "도구를 찾는 손목 사진",
}
"""기록의 종류. 앞 세션이 사용자에게 약속한 다섯(밀기·톡 걸음, 문 사진, 먼 보기, 손목 사진, 관절)에 당기기 걸음·놓기·영상을 더했고,
통 위의 도구를 스스로 집고 두기 시작하면서(12-28) 그 걸음과 장을 더했다"""


def dump(m: Message) -> str:
    return m.model_dump_json(exclude_defaults=False)


def write_run(folder: Path, card: RunCard, episodes: Iterable[Episode]) -> str:
    """판 하나를 쓴다 (`card.json`, `episodes.jsonl`). 지문을 돌려준다."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [dump(e) for e in episodes]
    tmp = folder / "episodes.tmp"
    tmp.write_text("".join(s + "\n" for s in lines), encoding="utf-8")
    tmp.replace(folder / "episodes.jsonl")
    (folder / "card.json").write_text(
        json.dumps(json.loads(dump(card)), ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return fingerprint(folder)


def read_card(folder: Path) -> RunCard:
    card = RunCard.model_validate_json((folder / "card.json").read_text(encoding="utf-8"))
    if card.schema_no != SCHEMA:
        raise ValueError(f"{folder}: 꼴의 판 {card.schema_no}은 읽지 못한다 (지금 {SCHEMA})")
    return card


def read_episodes(folder: Path) -> Iterator[Episode]:
    with (folder / "episodes.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Episode.model_validate_json(line)


def fingerprint(folder: Path) -> str:
    """판 하나의 지문: 표지와 시도 기록의 내용. 같은 판 폴더를 같은 코드로 옮기면 같다."""
    h = hashlib.sha256()
    for name in ("card.json", "episodes.jsonl"):
        h.update(name.encode())
        h.update((folder / name).read_bytes())
    return h.hexdigest()


def runs_in(dataset: Path, source: Source = "real") -> list[Path]:
    """데이터셋의 판 폴더들 (이름 차례 = 날짜 차례)."""
    return sorted(p.parent for p in (dataset / source).glob("*/card.json"))
