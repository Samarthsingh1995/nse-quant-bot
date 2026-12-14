from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, DefaultDict, List, Optional


@dataclass(slots=True)
class Event:
    type: str
    payload: Any
    timestamp: datetime = field(default_factory=datetime.utcnow)


class EventBus:
    """Simple sync/async event bus used to decouple pipeline stages.

    The platform primarily runs deterministically in backtests (sync),
    but the same bus supports async handlers for paper/live loops.
    """

    def __init__(self) -> None:
        self._subs: DefaultDict[str, List[Callable[[Event], Any]]] = defaultdict(list)
        self._queue: asyncio.Queue[Event] | None = None

    def subscribe(self, event_type: str, handler: Callable[[Event], Any]) -> None:
        self._subs[event_type].append(handler)

    def publish(self, event: Event) -> None:
        for handler in list(self._subs.get(event.type, [])):
            handler(event)
        # also notify wildcard subscribers
        for handler in list(self._subs.get("*", [])):
            handler(event)

    def emit(self, event_type: str, payload: Any, timestamp: Optional[datetime] = None) -> Event:
        evt = Event(type=event_type, payload=payload, timestamp=timestamp or datetime.now(timezone.utc))
        self.publish(evt)
        return evt

    # Async bridge (used by paper-live loop)
    def ensure_queue(self) -> asyncio.Queue[Event]:
        if self._queue is None:
            self._queue = asyncio.Queue()

            def _enqueue(evt: Event) -> None:
                assert self._queue is not None
                try:
                    self._queue.put_nowait(evt)
                except asyncio.QueueFull:
                    pass

            self.subscribe("*", _enqueue)
        return self._queue

    async def next(self) -> Event:
        q = self.ensure_queue()
        return await q.get()
