"""처음 쌓는 차례 (0001의 처음 쌓기, 0003의 2).

층마다 아래부터 쌓는다. 층 안에서는 옆으로 들어와 놓는 자리를 먼저 놓고(그 층 가운데 블록보다 먼저여야 한다), 나머지는
값 파일의 차례대로 놓는다. 층 안의 차례는 아직 가정이다 (status.md의 정할 것).
"""

from jenga_tower.params import JengaParams


def build_order(params: JengaParams) -> list[tuple[int, int]]:
    """놓는 차례: (층, 자리)의 목록."""
    plan = params.build
    order: list[tuple[int, int]] = []
    for layer in range(1, params.tower.layers + 1):
        side = [i for i in plan.layer_order if (layer, i) in plan.side_approach]
        rest = [i for i in plan.layer_order if (layer, i) not in plan.side_approach]
        order.extend((layer, index) for index in side + rest)
    return order
