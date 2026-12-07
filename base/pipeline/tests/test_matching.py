from datetime import UTC, datetime, timedelta
from typing import Any

from horilab_pipeline.matching import allowed, approval_over, fits, size

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
APPROVAL = {"needs_approval": True}


def window(start_h: float, end_h: float, **extra: Any) -> dict[str, Any]:
    return {
        "from": (NOW + timedelta(hours=start_h)).isoformat(),
        "until": (NOW + timedelta(hours=end_h)).isoformat(),
        **extra,
    }


def test_a_job_fits_when_every_need_is_within_the_specs() -> None:
    specs = {"gpu_mem_gb": 12, "ram_gb": 32, "cpus": 12}
    assert fits({}, specs)
    assert fits({"gpu_mem_gb": 12, "ram_gb": 16, "cpus": 8}, specs)
    assert not fits({"gpu_mem_gb": 16}, specs)
    # 그래픽카드가 없는 맥북에는 그래픽카드 일이 가지 않는다
    assert not fits({"gpu_mem_gb": 1}, {"ram_gb": 8, "cpus": 8})
    # NAS 파일을 오가는 일은 rclone이 있는 PC로만 간다
    assert not fits({"nas_files": 1}, specs)
    assert fits({"nas_files": 1}, specs | {"nas_files": 1.0})
    # CVAT 일감을 오가는 일은 CVAT가 있는 PC로만 간다 (jenga 0010)
    assert not fits({"cvat": 1}, specs)
    assert fits({"cvat": 1}, specs | {"cvat": 1.0})


def test_bigger_jobs_rank_by_graphics_memory_then_ram_then_cpus() -> None:
    assert size({}) == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert size({"gpu_mem_gb": 8, "cpus": 4}) == (8.0, 0.0, 4.0, 0.0, 0.0)
    assert size({"gpu_mem_gb": 4}) > size({"ram_gb": 16}) > size({"cpus": 16}) > size({})


def test_workers_without_the_approval_rule_take_any_job() -> None:
    assert allowed(None, {}, "home", NOW)
    assert allowed(window(-3, -1), {"needs_approval": False}, "home", NOW)


def test_an_approval_worker_takes_only_approved_jobs_inside_the_window() -> None:
    assert not allowed(None, APPROVAL, "away", NOW)
    assert allowed(window(-1, 2), APPROVAL, "away", NOW)
    assert allowed(window(-1, 2, worker="away"), APPROVAL, "away", NOW)
    assert not allowed(window(1, 3), APPROVAL, "away", NOW)  # 아직 아니다
    assert not allowed(window(-3, -1), APPROVAL, "away", NOW)  # 지났다
    assert not allowed(window(-1, 2, worker="other"), APPROVAL, "away", NOW)
    # 시간대가 없거나 읽지 못하는 승인은 승인이 아니다
    assert not allowed(
        {"from": "2026-12-06T11:00", "until": "2026-12-06T14:00"}, APPROVAL, "away", NOW
    )
    assert not allowed({"from": "어제"}, APPROVAL, "away", NOW)


def test_a_running_job_stops_when_its_approval_ends() -> None:
    assert not approval_over(window(-1, 2), APPROVAL, NOW)
    assert approval_over(window(-3, -1), APPROVAL, NOW)
    assert approval_over(None, APPROVAL, NOW)
    assert not approval_over(None, {}, NOW)
