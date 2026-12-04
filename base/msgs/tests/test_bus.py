"""버스의 봉투와 바탕 메시지: horibot 버스와 같은 꼴이고, 넣은 메시지가 그대로 나온다."""

import json

import pytest

from horilab_msgs import Envelope, Health, RunInfo, Shutdown, StepRecord, type_name, unwrap, wrap


def test_type_names_are_snake_case() -> None:
    assert type_name(RunInfo) == "run_info"
    assert type_name(Health) == "health"
    assert type_name(StepRecord) == "step_record"


def test_a_message_goes_through_the_envelope() -> None:
    envelope = wrap(Health(state="ok", detail="기록 중"), sender="recorder", seq=3, t=1200)
    back = Envelope.model_validate_json(envelope.model_dump_json(exclude_none=True))
    assert unwrap(back, Health) == Health(state="ok", detail="기록 중")
    with pytest.raises(ValueError, match="shutdown"):
        unwrap(back, Shutdown)


def test_the_envelope_has_the_horibot_bus_fields() -> None:
    """horibot 0050의 3: {sender, type, id, seq, t, body}. 번호가 없는 메시지는 id를 싣지 않는다."""
    envelope = wrap(Shutdown(reason="띄우개가 끈다"), sender="launcher", seq=0, t=5)
    data = json.loads(envelope.model_dump_json(exclude_none=True))
    assert data == {
        "sender": "launcher",
        "type": "shutdown",
        "seq": 0,
        "t": 5,
        "body": {"reason": "띄우개가 끈다"},
    }
    numbered = wrap(Shutdown(), sender="game", seq=1, t=6, id=42)
    assert json.loads(numbered.model_dump_json(exclude_none=True))["id"] == 42
