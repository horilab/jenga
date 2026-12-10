"""톡 판단에 묻는 것 (2026-12-11, jenga CLAUDE.md "큰 방향" 2번): 톡 과녁 하나를 지금 칠지, 어떻게 다시 볼지.

흐름(판 도구, 뒤에 게임)이 다시 보기 후보를 자세 셈·길 검사로 내고, 판단(`jenga_policy.tap_judge`)이 고른다. 판단은
로봇과 카메라를 부르지 않는다. 답은 `JudgeAnswer`다 (고를 차례의 `Choice`, 꼴은 tap·view·skip).
"""

from typing import Annotated, Literal

from pydantic import Field

from horilab_msgs import Ask, Message, Vec3
from jenga_msgs.look import TwinFix
from jenga_msgs.scene import SceneState, Tried
from jenga_msgs.tower import Slot

ViewKind = Literal["frames", "back", "end", "corner", "exposure"]
"""다시 보기의 방식: frames 같은 자리에서 장을 더 받아 깊이를 겹친다(장 수), back 카메라 축으로 물러난다(거리), end
과녁 끝면 앞에서 본다(각도), corner 탑 모서리에서 두 옆면을 같이 본다(각도), exposure 같은 자리에서 노출을 바꾼다."""


class ViewOption(Message):
    """갈 수 있는 다시 보기 하나."""

    name: str
    """보기 이름 (시도 열쇠 `view:<name>`)"""
    kind: ViewKind
    distance_mm: Annotated[float, Field(gt=0.0)]
    """그 자리에서 트윈 면까지 카메라 거리의 어림"""
    push_held: Annotated[float, Field(ge=0.0, le=1.0)]
    """그 자리에서 보일 트윈 면이 미는 쪽을 잡을 몫의 어림 (면 법선과 미는 쪽 cos²의 평균, `TwinFix.held`와 같은 값)"""


class TapJudgeRequest(Ask):
    """톡 판단에 묻는 것. 답은 `JudgeAnswer`다."""

    target: Annotated[int, Field(ge=0)]
    """과녁의 장면 번호"""
    slot: Slot
    push: Vec3
    """미는 쪽 (셀 좌표 단위 벡터)"""
    scene: SceneState
    fix: TwinFix | None = None
    """과녁에 마지막으로 닿은 뒤, 과녁 둘레를 본 장으로 맞춘 트윈 옮김 (없으면 그 뒤로 잘 본 장이 없다)"""
    fix_kind: ViewKind | Literal["tap_view"] | None = None
    """fix를 낸 보기의 방식 (톡 자세에서 본 앞 장이면 tap_view)"""
    views: list[ViewOption] = Field(default_factory=list)
    tried: list[Tried] = Field(default_factory=list)
    """이 판에서 앞선 시도 (차례대로): 톡은 `tap:<번호>`, 더듬어 치기는 `tap:<번호>:더듬기<mm>`, 보기는 `view:<이름>`"""
    probe_mm: Annotated[float, Field(gt=0.0)] | None = None
    """더듬어 치기 (2026-12-11): 앞 톡이 손가락을 끝까지 보내도 과녁이 움직이지 않았으면(끝면이 셈보다 멀다), 톡 출발을
    고친 트윈 자리에서 미는 쪽으로 모두 이만큼 더 보내 다시 칠 수 있다. 흐름이 내고, 없으면 그 후보가 없다"""
