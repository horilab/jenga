"""바탕 메시지: 여러 응용이 같이 쓰는 메시지의 틀과 자세 (jenga docs/decisions/0003-run-side-structure.md의 1).

젠가를 모른다 (horibot 0046의 4의 경계 6). 건강, 시각, 판 정보, 구간 표시는 모듈 틀을 만들 때 더한다 (0003의 9의 단계 3).
"""

from horilab_msgs.base import Message, Quat, Vec3
from horilab_msgs.pose import Pose, quat_to_rotation, rotation_to_quat

__all__ = ["Message", "Pose", "Quat", "Vec3", "quat_to_rotation", "rotation_to_quat"]
