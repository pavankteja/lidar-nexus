"""Frame ring buffer: Redis-backed when available, in-process otherwise."""

from __future__ import annotations

import logging
import os
from collections import deque

logger = logging.getLogger("nexus.frame_buffer")


class MemoryFrameBuffer:
    def __init__(self, capacity: int = 60):
        self._frames: deque[bytes] = deque(maxlen=capacity)

    def push(self, packet: bytes) -> None:
        self._frames.append(packet)

    def latest(self) -> bytes | None:
        return self._frames[-1] if self._frames else None

    def __len__(self) -> int:
        return len(self._frames)


class RedisFrameBuffer:
    KEY = "nexus:frames"

    def __init__(self, url: str, capacity: int = 60):
        import redis

        self._r = redis.from_url(url)
        self._r.ping()
        self.capacity = capacity

    def push(self, packet: bytes) -> None:
        pipe = self._r.pipeline()
        pipe.rpush(self.KEY, packet)
        pipe.ltrim(self.KEY, -self.capacity, -1)
        pipe.execute()

    def latest(self) -> bytes | None:
        return self._r.lindex(self.KEY, -1)

    def __len__(self) -> int:
        return int(self._r.llen(self.KEY))


def create_frame_buffer(capacity: int = 60):
    url = os.environ.get("NEXUS_REDIS_URL")
    if url:
        try:
            buf = RedisFrameBuffer(url, capacity)
            logger.info("frame buffer: redis at %s", url)
            return buf
        except Exception:
            logger.warning("frame buffer: redis at %s unreachable, using "
                           "in-memory buffer (new clients on other workers "
                           "will not get instant replay)", url, exc_info=True)
    return MemoryFrameBuffer(capacity)

