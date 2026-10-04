"""把击点量化成网格上的音符列表，供后处理与写 MIDI 使用。

slot：从第 1 小节起点算起的 16 分音符序号（每拍 4 格）。
"""
from dataclasses import dataclass

import numpy as np

from .grid import Grid
from .transcribe import DrumHits

SLOTS_PER_BEAT = 4


@dataclass
class Note:
    slot: int
    cls: str          # BD / SD / TT / HH / CY
    strength: float   # 模型置信度 0~1


def slots_per_bar(grid: Grid) -> int:
    return SLOTS_PER_BEAT * grid.beats_per_bar


def quantize(hits: DrumHits, grid: Grid):
    """返回 (按 slot 排序的音符列表, 统计信息)。同一格同一鼓件只保留置信度最高的一个。"""
    step = grid.beat / SLOTS_PER_BEAT
    best, devs = {}, []
    for cls, times in hits.times.items():
        for t, s in zip(times, hits.strength[cls]):
            pos = (t - grid.bar_start) / step
            q = int(round(pos))
            devs.append(abs(pos - q) * step * 1000)
            if (q, cls) not in best or s > best[(q, cls)].strength:
                best[(q, cls)] = Note(q, cls, float(s))
    notes = sorted(best.values(), key=lambda n: (n.slot, n.cls))
    stats = {"dev_median_ms": float(np.median(devs)) if devs else 0.0,
             "dev_p95_ms": float(np.percentile(devs, 95)) if devs else 0.0}
    return notes, stats
