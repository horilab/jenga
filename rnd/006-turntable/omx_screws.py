"""OMX STEP: PR33_C02_ASM에 놓인 탭 나사마다 자리(원점)와 축을 내고, OpenRB-150 구멍 축 위의 것을 고른다.

python -I omx_screws.py <stp>
"""

import re, sys
import numpy as np

sys.argv_saved = list(sys.argv)
src = sys.argv[1]
exec(
    open("omx_place.py", encoding="utf-8")
    .read()
    .split("np.set_printoptions")[0]
    .replace("sys.argv[1]", "src")
)
holes = [
    np.array(h)
    for h in ((-29.5, 15.0, 8.0), (-50.0, 15.0, 8.0), (-29.5, 15.0, -53.5), (-50.0, 15.0, -53.5))
]
for kind in ("PTS2_M2X6", "PTS2_M2X8", "PTS2_M2X10", "BTS2_M2_6X6", "BTS2_M2_6X8"):
    name = f"Placement of {kind} with respect to PR33_C02_ASM"
    for i, e in ents.items():
        if not (e.startswith("PRODUCT_DEFINITION_SHAPE") and name in e):
            continue
        cdsr = next(
            x
            for x in ents.values()
            if x.startswith("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION") and ref(x)[-1] == i
        )
        rel = ents[ref(cdsr)[0]]
        idt = re.search(r"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION\(#(\d+)\)", rel).group(1)
        r = ref(ents[idt])
        T = axis2(r[1]) @ np.linalg.inv(axis2(r[0]))
        o, z = T[:3, 3], T[:3, 2]
        for h in holes:
            d = float(np.hypot(o[0] - h[0], o[2] - h[2]))
            if d < 3.0:
                print(
                    kind,
                    "origin",
                    np.round(o, 2),
                    "axes x",
                    np.round(T[:3, 0], 2),
                    "z",
                    np.round(z, 2),
                    "xz-dist",
                    round(d, 2),
                    "hole",
                    h,
                )
