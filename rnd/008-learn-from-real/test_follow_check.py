"""위층 되밀기 (`follow_check.push_back`): 트윈을 실제로 돌린다."""

import extract as ex
import follow_check as fc
import numpy as np


def test_pushing_back_moves_the_layers_above_and_leaves_the_block(monkeypatch) -> None:
    """위층이 따라온 탑(씨앗 12)에서 한 번 되밀면 위층은 처음 자리로 돌아가고, 나온 블록은 그 자리에 남는다."""
    monkeypatch.setattr(fc, "BACKS", 1)
    monkeypatch.setattr(ex.Attempt, "_away", lambda self, action: self._finish("out"))
    done = fc.one(12, back=True)
    assert np.mean([s["over_mm"] for s in done["steps"][:3]]) >= fc.REAL_MM[0]
    (back,) = done["backs"]
    assert back["over_before_mm"] > 4.0 and abs(back["over_after_mm"]) <= 1.0
    assert abs(back["block_mm"]) < 1.0
    assert done["end"] == "out"
