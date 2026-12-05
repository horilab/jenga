// 맨 위 띠의 상태 칩 (jenga 0005의 2). 색은 쓰는 앱의 색 변수(ok, accent, warn, mute)를 따른다.

import type { ReactNode } from "react";

export type Tone = "ok" | "lock" | "bad" | "off";

const DOT: Record<Tone, string> = {
  ok: "bg-ok",
  lock: "bg-accent",
  bad: "bg-warn",
  off: "bg-mute",
};

export function Chip({ tone, children }: { tone: Tone; children: ReactNode }) {
  const bad = tone === "bad";
  return (
    <span
      data-tone={tone}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] leading-tight whitespace-nowrap ${
        bad ? "border-warn-line bg-warn-soft text-warn" : "border-line text-ink"
      }`}
    >
      <span className={`size-1.5 rounded-full ${DOT[tone]}`} />
      {children}
    </span>
  );
}
