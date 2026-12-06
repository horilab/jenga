"""처음 쌓는 차례."""

from dataclasses import replace
from pathlib import Path

from jenga_tower import build_order, load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")


def test_order_covers_every_slot_once_layer_by_layer() -> None:
    order = build_order(P)
    assert len(order) == 39
    assert len(set(order)) == 39
    layers = [layer for layer, _ in order]
    assert layers == sorted(layers)


def test_side_approach_slot_goes_before_the_middle() -> None:
    # 13층 탑에는 옆으로 들어와 놓는 자리가 없다. 15층 탑의 15층 왼쪽 끝처럼 생기면 그 층 가운데보다 먼저 놓는다
    side = replace(P, build=replace(P.build, side_approach=frozenset({(13, 1)})))
    order = build_order(side)
    assert order.index((13, 1)) < order.index((13, 0))


def test_other_layers_follow_the_layer_order() -> None:
    order = build_order(P)
    for layer in (1, 2, 13):
        assert [i for k, i in order if k == layer] == list(P.build.layer_order)
