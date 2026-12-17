"""Per-client rate limiting with a token bucket.

Why limit at all: every chat request can cost money (model calls) and ties
up a worker thread for seconds. One client in a loop can exhaust both for
everyone. The per-session budget caps *spend*; this caps *rate*.

The token bucket
----------------
Each client has a bucket holding up to `capacity` tokens. Tokens drip in at
a steady `rate`. A request takes one token; with none left it is refused
with 429 and a `Retry-After` saying exactly when the next token arrives.

    capacity 10, rate 30/min:   a burst of 10 requests is fine,
                                then one every 2 seconds

That shape is the point. Real clients are bursty — a user asks three
follow-ups in quick succession, then reads for a minute — and a token
bucket allows the burst while bounding the average. The alternatives each
get one of those wrong:

    fixed window     "30 per calendar minute" allows 60 in two seconds
                     across a minute boundary (30 at :59, 30 at :00)
    sliding log      exact, but stores a timestamp per request per client

The bucket needs two numbers per client and no timer: tokens are topped
up lazily, from the time elapsed, whenever the client next shows up.

Limits
------
In memory, so it is per process. With several server replicas behind a load
balancer each would allow the full rate. The fix then is the same algorithm
in Redis, run as one atomic script so two replicas cannot both take the
last token. One process needs none of that.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated: float


@dataclass(frozen=True, slots=True)
class RateDecision:
    allowed: bool
    remaining: int
    retry_after_seconds: int  # 0 when allowed


class RateLimiter:
    """Thread-safe token buckets, one per client key."""

    def __init__(
        self,
        *,
        rate_per_minute: float,
        burst: int,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate = rate_per_minute / 60.0  # tokens per second
        self._capacity = float(burst)
        self._max_clients = max_clients
        self._clock = clock
        # Ordered by last use, so the least recently seen client is evicted
        # first when the table is full. Without a bound, a stream of
        # requests from random addresses grows this dict forever.
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str, cost: float = 1.0) -> RateDecision:
        now = self._clock()
        with self._lock:
            bucket = self._buckets.pop(key, None)
            if bucket is None:
                bucket = _Bucket(tokens=self._capacity, updated=now)
            else:
                # Lazy refill: add what dripped in since the last visit.
                elapsed = now - bucket.updated
                bucket.tokens = min(self._capacity, bucket.tokens + elapsed * self._rate)
                bucket.updated = now

            self._buckets[key] = bucket  # re-inserted at the most-recent end
            if len(self._buckets) > self._max_clients:
                self._buckets.popitem(last=False)

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return RateDecision(True, int(bucket.tokens), 0)

            shortfall = cost - bucket.tokens
            wait = math.ceil(shortfall / self._rate) if self._rate > 0 else 60
            return RateDecision(False, 0, max(wait, 1))
