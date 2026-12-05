// 할 일 카드의 틀 (0005의 2, 7의 차례 1): 로봇 쪽 상태만 보고 잠금 풀기를 내민다. 판의 카드 일곱은 게임과 이을 때
// 더한다 (차례 2).

import type { LockRef, RobotView } from "@horilab/web";

export function RobotCard({
  robot,
  disabled,
  onUnlock,
}: {
  robot: RobotView | undefined;
  /** 상태를 1초 넘게 받지 못했다: 옛 화면을 보고 누르지 않게 막는다 */
  disabled: boolean;
  onUnlock: (lock: LockRef) => void;
}) {
  if (robot === undefined) {
    return (
      <section className="grid gap-2">
        <h3 className="m-0 text-[17px]">백엔드에 붙는 중이에요</h3>
      </section>
    );
  }
  const lock = robot.lock;
  if (lock) {
    return (
      <section className="grid gap-2">
        <p className="m-0 text-[11px] font-semibold text-accent">사람이 할 일</p>
        <h3 className="m-0 text-[17px]">{lock.reason}</h3>
        <p className="m-0 text-[13px]">팔이 잠겨 있어요. 다 하면 잠금을 풀어 주세요.</p>
        <button
          type="button"
          disabled={disabled}
          onClick={() => onUnlock({ reason: lock.reason, since_ms: lock.since_ms })}
          className="min-h-11 w-full rounded-[10px] border border-accent bg-accent px-3 text-[14px] font-semibold text-on-accent disabled:opacity-45"
        >
          잠금 풀기
        </button>
        <p className="m-0 text-[11.5px] text-mute">게임패드 A를 1초 눌러도 풀려요.</p>
      </section>
    );
  }
  if (robot.stopped) {
    return (
      <section className="grid gap-2">
        <p className="m-0 text-[11px] font-semibold text-warn">멈춤</p>
        <h3 className="m-0 text-[17px]">로봇이 섰어요</h3>
        <p className="m-0 text-[13px]">{robot.stopped}</p>
      </section>
    );
  }
  return (
    <section className="grid gap-2">
      <h3 className="m-0 text-[17px]">팔이 풀려 있어요</h3>
      <p className="m-0 text-[13px]">로봇 차례에는 팔이 움직여요. 손을 탑에서 떼 주세요.</p>
    </section>
  );
}
