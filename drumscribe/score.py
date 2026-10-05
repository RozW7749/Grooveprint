"""把击点量化成网格上的音符列表，供后处理与写 MIDI 使用。

slot：从第 1 小节起点算起的 16 分音符序号。网格可变速，位置按所在拍内的比例换算。
"""
from dataclasses import dataclass

import numpy as np

from .grid import Grid
from .transcribe import DrumHits


@dataclass
class Note:
    slot: int
    cls: str          # BD / SD / TT / HH / CY
    strength: float   # 模型置信度 0~1


def slots_per_bar(grid: Grid) -> int:
    return grid.slots_per_bar


def quantize(hits: DrumHits, grid: Grid):
    """返回 (按 slot 排序的音符列表, 统计信息)。同一格同一鼓件只保留置信度最高的一个。"""
    best, devs = {}, []
    for cls, times in hits.times.items():
        for t, s in zip(times, hits.strength[cls]):
            pos = grid.slot_of(float(t))
            q = int(round(pos))
            devs.append(abs(float(t) - grid.slot_time(q)) * 1000)
            if (q, cls) not in best or s > best[(q, cls)].strength:
                best[(q, cls)] = Note(q, cls, float(s))
    notes = sorted(best.values(), key=lambda n: (n.slot, n.cls))
    stats = {"dev_median_ms": float(np.median(devs)) if devs else 0.0,
             "dev_p95_ms": float(np.percentile(devs, 95)) if devs else 0.0}
    return notes, stats
