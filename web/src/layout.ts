// 배치 (0005의 2): 앱 하나에 배치 둘. 넓으면 PC 배치(세 칸), 좁으면 폰 배치(위아래)다. 누름 기록의 "어느 화면"도
// 배치로 가른다.

import type { ScreenKind } from "@horilab/web";
import { useSyncExternalStore } from "react";

/** 이 폭 이상이면 넓은 배치 [CSS px] */
export const WIDE_PX = 900;
const QUERY = `(min-width: ${WIDE_PX}px)`;

function subscribe(changed: () => void): () => void {
  const media = window.matchMedia(QUERY);
  media.addEventListener("change", changed);
  return () => media.removeEventListener("change", changed);
}

export function useScreenKind(): ScreenKind {
  return useSyncExternalStore(subscribe, () => (window.matchMedia(QUERY).matches ? "pc" : "phone"));
}
