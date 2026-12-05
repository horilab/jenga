// 정지 단추 (jenga 0005의 2, 3): 늘 같은 자리에 있고 막지 않는다. 화면의 정지는 편의이고, 확실한 정지는 펜던트의 정지와
// 전원이다 (단추 밑에 적는다. 게임패드는 보조).

export function StopButton({ onStop }: { onStop: () => void }) {
  return (
    <button
      type="button"
      onClick={onStop}
      className="min-h-11 w-full rounded-[10px] border border-danger bg-danger px-3 text-[15px] font-semibold tracking-wider text-on-danger"
    >
      정지
    </button>
  );
}

export const SURE_STOP = "확실한 정지는 펜던트의 정지와 전원";
