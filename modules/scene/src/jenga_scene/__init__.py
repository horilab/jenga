"""장면 (jenga docs/decisions/0003-run-side-structure.md의 1, 걸음 2): 본 것과 한 일을 모아 블록마다 자세·흩어짐·꼴·
관계를 든다. 계산만 한다 (통신과 기록은 게임 흐름이 한다).

- scene: 장면(`Scene`), 꼴(`shape_of`), 지문(`fingerprint`, `same_scene`)
- landmarks: 보기마다 그 사진의 블록을 장면의 블록에 짝지어 책상 위 옮김·돌림을 푸는 셈 (걸음 0의 실험 2)
"""

from jenga_scene.scene import Scene, fingerprint, same_scene, shape_of, yaw_deg_of

__all__ = ["Scene", "fingerprint", "same_scene", "shape_of", "yaw_deg_of"]
