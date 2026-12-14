"""번호판 스캔과 주차 영상 분석이 공유하는 세션별 FIFO 큐."""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock


class SessionBusyError(RuntimeError):
    """같은 세션에서 이미 영상을 처리하고 있다."""


class SessionNotFoundError(LookupError):
    """해당 세션에서 완료된 번호판 스캔이 없다."""


@dataclass(frozen=True)
class ScanSlot:
    order: int
    plate: str | None

    @property
    def result(self) -> str:
        return self.plate or "error"


@dataclass
class PlateQueue:
    slots: deque[ScanSlot] = field(default_factory=deque)
    next_order: int = 1

    def append(self, plate: str | None) -> ScanSlot:
        slot = ScanSlot(order=self.next_order, plate=plate)
        self.slots.append(slot)
        self.next_order += 1
        return slot

    def take(self) -> ScanSlot | None:
        return self.slots.popleft() if self.slots else None

    def snapshot(self) -> tuple[ScanSlot, ...]:
        return tuple(self.slots)


@dataclass
class _Session:
    queue: PlateQueue = field(default_factory=PlateQueue)
    scan_completed: bool = False
    lock: Lock = field(default_factory=Lock)


_sessions: dict[str, _Session] = {}
_sessions_lock = Lock()


@contextmanager
def _session_queue(session_id: str, *, scanning: bool) -> Iterator[PlateQueue]:
    with _sessions_lock:
        session = _sessions.get(session_id)
        if session is None:
            if not scanning:
                raise SessionNotFoundError("이 세션에서 번호판 영상을 먼저 스캔해 주세요.")
            session = _sessions[session_id] = _Session()
        if not session.lock.acquire(blocking=False):
            raise SessionBusyError("이 세션에서 영상을 처리 중이에요. 완료된 뒤 다시 요청해 주세요.")

    try:
        if not scanning and not session.scan_completed:
            raise SessionNotFoundError("이 세션에서 번호판 영상을 먼저 스캔해 주세요.")
        # 분석이 실패하면 이미 추가하거나 꺼냈던 번호판까지 이전 상태로 되돌린다.
        pending = PlateQueue(deque(session.queue.slots), session.queue.next_order)
        yield pending
        session.queue = pending
        if scanning:
            session.scan_completed = True
    finally:
        if not session.scan_completed:
            with _sessions_lock:
                _sessions.pop(session_id)
        session.lock.release()


def scan_session(session_id: str):
    return _session_queue(session_id, scanning=True)


def parking_session(session_id: str):
    return _session_queue(session_id, scanning=False)
