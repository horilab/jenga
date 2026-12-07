"""일과 일꾼 맞추기 (jenga 0008의 3): 드는 것(그래픽카드 메모리, RAM, CPU 수, NAS 파일), 고르는 차례, 승인.

승인을 받아야 하는 일꾼(집 밖 PC)은 승인이 붙은 일만, 그 시간 안에서만 가져간다. 그 규칙은 그 PC의 설정
파일(WORKER_NEEDS_APPROVAL)에 있어 표에서 바꿀 수 없다: 깜빡해도 저절로 쓰이지 않게 한다. 시각은 NAS의 now()다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

# nas_files: NAS 파일에 닿는 PC면 1 (설정 파일에 rclone과 그 설정이 있다). 사진과 데이터셋을 오가는 일이 쓴다
# cvat: 정답 도구(CVAT)가 있는 PC면 1 (설정 파일에 CVAT_URL이 있다, jenga 0010). CVAT 일감을 오가는 일이 쓴다
RESOURCES = ("gpu_mem_gb", "ram_gb", "cpus", "nas_files", "cvat")


def fits(needs: dict[str, Any], specs: dict[str, Any]) -> bool:
    """일이 드는 것이 모두 일꾼의 사양 안이면 참이다. 적지 않은 것은 0으로 본다."""
    return all(float(needs.get(key) or 0) <= float(specs.get(key) or 0) for key in RESOURCES)


def size(needs: dict[str, Any]) -> tuple[float, ...]:
    """일의 크기 (그래픽카드 메모리, RAM, CPU 수 차례). 급한 차례가 같으면 일꾼은 들어가는 일 가운데 큰 일부터
    잡는다: 큰 일은 큰 PC만 할 수 있어, 작은 일 뒤에서 기다리면 그 PC만 늦게까지 돈다 (2026-12-06 세 대 시험)."""
    return tuple(float(needs.get(key) or 0) for key in RESOURCES)


def _window(approval: dict[str, Any]) -> tuple[datetime, datetime] | None:
    """승인 시간 (시작, 끝). 시간대가 없거나 읽지 못하면 None이다 (승인 없음으로 본다)."""
    try:
        start = datetime.fromisoformat(str(approval["from"]))
        end = datetime.fromisoformat(str(approval["until"]))
    except (KeyError, ValueError):
        return None
    if start.tzinfo is None or end.tzinfo is None:
        return None
    return start, end


def allowed(
    approval: dict[str, Any] | None, rules: dict[str, Any], worker: str, now: datetime
) -> bool:
    """이 일꾼이 지금 이 일을 가져가도 되나."""
    if not rules.get("needs_approval"):
        return True
    if not approval or approval.get("worker") not in (None, worker):
        return False
    window = _window(approval)
    return window is not None and window[0] <= now <= window[1]


def approval_over(approval: dict[str, Any] | None, rules: dict[str, Any], now: datetime) -> bool:
    """승인을 받아야 하는 일꾼에게 승인 시간이 끝났나 (돌던 일을 멈출 때)."""
    if not rules.get("needs_approval"):
        return False
    window = _window(approval) if approval else None
    return window is None or now > window[1]
