"""Small in-memory limiter: per-client sliding windows plus one global daily cap that protects the free API quota."""
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_minute=6, per_day=40, global_per_day=400, clock=time.time):
        self.per_minute, self.per_day, self.global_per_day = per_minute, per_day, global_per_day
        self.clock = clock
        self.hits = defaultdict(deque)
        self.day_start = clock()
        self.global_count = 0

    def check(self, client: str):
        """Returns (allowed, reason). Records the hit only when allowed."""
        now = self.clock()
        if now - self.day_start >= 86400:
            self.day_start, self.global_count = now, 0
            self.hits.clear()
        if self.global_count >= self.global_per_day:
            return False, "daily_cap"
        q = self.hits[client]
        while q and now - q[0] >= 86400:
            q.popleft()
        if len(q) >= self.per_day:
            return False, "per_day"
        if sum(1 for t in q if now - t < 60) >= self.per_minute:
            return False, "per_minute"
        q.append(now)
        self.global_count += 1
        return True, None
