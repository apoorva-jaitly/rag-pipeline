"""Latency instrumentation.

Measuring each stage separately (embed, retrieve, generate) is what makes a
latency budget actionable: it tells you whether to optimize the index, the
embedder, or the model call. Without stage-level timing, 'the pipeline is
slow' is not a debuggable statement.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Timings:
    stages: dict = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = (time.perf_counter() - start) * 1000.0

    @property
    def total_ms(self) -> float:
        return sum(self.stages.values())

    def summary(self) -> str:
        parts = [f"{name}={ms:.1f}ms" for name, ms in self.stages.items()]
        return f"total={self.total_ms:.1f}ms ({', '.join(parts)})"
