"""多帧过滤简易活体/稳定性防御。"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from configs.config import LIVENESS


class MultiFrameFilter:
    def __init__(
        self,
        window: int | None = None,
        min_hits: int | None = None,
        max_jitter: float | None = None,
    ):
        self.window = window or LIVENESS["window"]
        self.min_hits = min_hits or LIVENESS["min_hits"]
        self.max_jitter = max_jitter or LIVENESS["max_center_jitter"]
        self._buf: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.window))

    def update(self, session_id: str, detection: dict[str, Any] | None) -> dict[str, Any]:
        buf = self._buf[session_id]
        if detection is None or not detection.get("matched"):
            buf.append(None)
            return {"passed": False, "reason": "no_match", "hits": 0, "stable": False}

        buf.append(
            {
                "user_id": detection.get("user_id"),
                "name": detection.get("name"),
                "score": detection.get("score"),
                "center": detection.get("center"),
            }
        )
        valid = [x for x in buf if x is not None]
        if len(valid) < self.min_hits:
            return {"passed": False, "reason": "not_enough_frames", "hits": len(valid), "stable": False}

        # 同一人连续命中
        names = {x["user_id"] for x in valid}
        if len(names) != 1:
            return {"passed": False, "reason": "identity_switch", "hits": len(valid), "stable": False}

        centers = np_centers(valid)
        jitter = float(((centers - centers.mean(axis=0)) ** 2).sum(axis=1).mean() ** 0.5)
        stable = jitter <= self.max_jitter
        return {
            "passed": bool(stable and len(valid) >= self.min_hits),
            "reason": None if stable else "unstable_pose",
            "hits": len(valid),
            "stable": stable,
            "jitter": jitter,
            "user_id": valid[-1]["user_id"],
            "name": valid[-1]["name"],
            "score": valid[-1]["score"],
        }

    def reset(self, session_id: str):
        self._buf.pop(session_id, None)


def np_centers(valid: list[dict]) -> "np.ndarray":
    import numpy as np

    return np.array([x["center"] for x in valid], dtype=np.float32)
