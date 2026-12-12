"""STEP 글에서 "Placement of A with respect to B" 변환(ITEM_DEFINED_TRANSFORMATION의 두 AXIS2_PLACEMENT_3D)을 읽어
A가 B 좌표에서 어디 있는지 낸다. 받침 STL(m 단위)에서 OpenRB-150 나사 구멍 축 둘레의 높이도 본다.

    python -I omx_place.py <stp> <base_stl>
"""

import re
import sys

import numpy as np
import trimesh

text = open(sys.argv[1], encoding="latin-1").read()
ents: dict[str, str] = {}
for m in re.finditer(r"#(\d+)\s*=\s*(.*?);\s*(?=#\d+\s*=|ENDSEC)", text, re.S):
    ents[m.group(1)] = " ".join(m.group(2).split())


def ref(s: str) -> list[str]:
    return re.findall(r"#(\d+)", s)


def point(i: str) -> np.ndarray:
    return np.array(
        [
            float(v)
            for v in re.findall(r"[-+0-9.Ee]+", ents[i].split("(", 1)[1].split("'", 2)[-1])[:3]
        ]
    )


def axis2(i: str) -> np.ndarray:
    e = ents[i]
    r = ref(e)
    o = point(r[0])
    z = point(r[1]) if len(r) > 1 else np.array([0, 0, 1.0])
    x = point(r[2]) if len(r) > 2 else np.array([1.0, 0, 0])
    z = z / np.linalg.norm(z)
    x = x - z * (x @ z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, o
    return T


def placement(a: str, b: str) -> np.ndarray:
    """PRODUCT_DEFINITION_SHAPE('Placement of a with respect to b') → CONTEXT_DEPENDENT_SHAPE_REPRESENTATION →
    REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION → ITEM_DEFINED_TRANSFORMATION(두 AXIS2_PLACEMENT_3D).
    자식 좌표 → 부모 좌표 = item_2 · inv(item_1) (OCCT와 같은 읽기)."""
    name = f"Placement of {a} with respect to {b}"
    pds = next(i for i, e in ents.items() if e.startswith("PRODUCT_DEFINITION_SHAPE") and name in e)
    cdsr = next(
        e
        for e in ents.values()
        if e.startswith("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION") and ref(e)[-1] == pds
    )
    rel = ents[ref(cdsr)[0]]
    idt = re.search(r"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION\(#(\d+)\)", rel).group(1)
    r = ref(ents[idt])
    A, B = axis2(r[0]), axis2(r[1])
    print(f"  {a}: item1 origin {A[:3, 3]}, item2 origin {B[:3, 3]}")
    return B @ np.linalg.inv(A)


np.set_printoptions(precision=2, suppress=True)
T_rb = placement("OPENRB-150_ASM", "PR33_C02_ASM")
T_pcb = placement("BCM17-A01_1_0_1_ASM", "OPENRB-150_ASM")
T_base = placement("PR33_C02_BASE", "PR33_C02_ASM")
print("OpenRB-150_ASM in PR33_C02_ASM:\n", T_rb)
print("PCB(BCM17) in OpenRB-150_ASM:\n", T_pcb)
print("BASE in PR33_C02_ASM:\n", T_base)

holes_local = [np.array([sx * 10.25, sy * 30.75, 0.0, 1.0]) for sx in (1, -1) for sy in (1, -1)]
T = np.linalg.inv(T_base) @ T_rb @ T_pcb
axis = T[:3, 2]
print("hole axis in base frame", axis)
hb = [(T @ h)[:3] for h in holes_local]
for h in hb:
    print("hole in base frame [mm]", h)

mesh = trimesh.load(sys.argv[2])
mesh.apply_scale(1000.0)
print("base mesh bounds mm", mesh.bounds)
# 구멍 축 위로 광선을 쏴 받침 면이 어디서 만나는지 (보스 윗면, 바닥)
for h in hb:
    for sgn in (1, -1):
        o = h - sgn * axis * 200
        locs, _, _ = mesh.ray.intersects_location([o], [sgn * axis])
        if len(locs):
            d = sorted(round(float((p - h) @ axis), 2) for p in locs)
            print(f"hole {np.round(h, 1)} ray {sgn:+d}: hits at axis offsets {d}")
        break
