"""처음 쌓는 차례."""

from pathlib import Path

from jenga_tower import build_order, load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")


def test_order_covers_every_slot_once_layer_by_layer() -> None:
    order = build_order(P)
    assert len(order) == 45
    assert len(set(order)) == 45
    layers = [layer for layer, _ in order]
    assert layers == sorted(layers)


def test_side_approach_slot_goes_before_the_middle() -> None:
    order = build_order(P)
    assert order.index((15, 1)) < order.index((15, 0))


def test_other_layers_follow_the_layer_order() -> None:
    order = build_order(P)
    for layer in (1, 2, 14):
        assert [i for k, i in order if k == layer] == list(P.build.layer_order)
