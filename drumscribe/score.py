"""把击点量化成网格上的音符列表，供后处理、细分与写 MIDI 使用。

slot：从第 1 小节起点算起的格号（1 格 = 1/12 四分音符，见 grid.SLOTS_PER_QUARTER）。网格可变速，位置按所在拍内的比例换算。

节奏记谱（M8）：以四分音符为拍的拍号中，逐拍按原始击点的位置选择细分——
  16 分（格距 3）/ 8 分三连（格距 4）/ 6 连音（格距 2）；
摇摆段落（反拍集中在拍内约 2/3 处）中，落在 0.56~0.8 的反拍按平直 8 分记谱（另在分析结果中标注 Swing）。
四分三连、5/7 等质数连音暂不做（见 log.md）。
"""
from dataclasses import dataclass

import numpy as np

from .grid import SLOTS_PER_16TH, Grid
from .transcribe import DrumHits

ONSET_MERGE = 0.03       # 不同鼓件 30ms 内的击点视为同一时刻（判定细分用）
HEAD = 0.06              # 拍内位置 |φ| ≤ 0.06 视为拍头
FIT = 0.045              # 击点距某细分位置 ≤ 0.045 拍视为落在该位置上
SWING_WINDOW = 8         # 摇摆检测窗口（小节）
SWING_MIN_BEATS = 6      # 窗口内至少 6 个"拍头 + 单个后半拍击点"的拍
SWING_RANGE = (0.58, 0.8)
SWING_SHARE = 0.6        # 其中后半拍位于 SWING_RANGE 的比例
SONG_SWING = (0.6, 0.72)   # 整曲摇摆判断用的较窄区间
SWING_MIN_BARS = 4


@dataclass
class Note:
    slot: int
    cls: str                  # 大类：BD / SD / TT / HH / CY
    strength: float           # 模型置信度 0~1
    sub: str | None = None    # 细分类别（见 kit.SUBCLASSES）；None 表示未细分，写 MIDI 时取默认
    unit: int = SLOTS_PER_16TH   # 所在拍的细分格距：3 = 16 分，4 = 8 分三连，2 = 6 连音（写 MIDI 时值用）


def _merged_onsets(hits: DrumHits) -> np.ndarray:
    t = np.sort(np.concatenate([np.asarray(v, dtype=float) for v in hits.times.values() if len(v)] or [np.array([])]))
    keep = []
    for x in t:
        if not keep or x - keep[-1] > ONSET_MERGE:
            keep.append(x)
    return np.array(keep)


def _beat_positions(onsets, grid):
    """每个击点 → (拍序号, 拍内位置 φ ∈ [-0.125, 0.875))。"""
    x = np.array([grid.slot_of(float(t)) for t in onsets]) / grid.slots_per_beat
    beat = np.floor(x + 0.125).astype(int)
    return beat, x - beat


def _swing_bars(beat, phi, grid) -> set:
    """摇摆小节：以每小节为中心的 SWING_WINDOW 小节窗口内，"拍头 + 单个后半拍击点"的拍 ≥ SWING_MIN_BEATS，
    且其中后半拍位于 SWING_RANGE 的比例 ≥ SWING_SHARE。
    spikes/m8_subdiv.py：平直曲目后半拍中位 0.50；摇摆曲目（合成 A12、MDB CoolJazz / SwingJazz / Rockabilly / Reggae）0.63~0.66。"""
    bpb = grid.beats_per_bar
    per_beat = {}
    for b, p in zip(beat, phi):
        per_beat.setdefault(b, []).append(p)
    offs = {}                                      # 小节 → [后半拍 φ]
    for b, ps in per_beat.items():
        ps = np.array(ps)
        rest = ps[np.abs(ps) > HEAD]
        if np.any(np.abs(ps) <= HEAD) and len(rest) == 1 and rest[0] >= 0.4:
            offs.setdefault(b // bpb, []).append(rest[0])
    in_range = lambda xs: np.mean([SWING_RANGE[0] <= x <= SWING_RANGE[1] for x in xs])
    straight = lambda xs: np.mean([abs(x - 0.5) <= 0.06 for x in xs])
    every = [x for xs in offs.values() for x in xs]
    # 整曲摇摆：反拍稀疏的爵士（MDB SwingJazz 42 小节仅 19 个单反拍拍，任何窗口都凑不够）→ 全曲摇摆，局部明确平直的窗口除外
    # 整曲判断要求反拍集中在标准摇摆区间（0.60~0.72）：MDB FreeJazz 反拍散布 0.46~0.79，整曲按摇摆时 F 0.61 → 0.46
    song = len(every) >= 2 * SWING_MIN_BEATS and np.mean([SONG_SWING[0] <= x <= SONG_SWING[1] for x in every]) >= SWING_SHARE
    swing = set()
    half = SWING_WINDOW // 2
    for bar in {b // bpb for b in per_beat}:
        win = [x for k in range(bar - half, bar + half) for x in offs.get(k, [])]
        enough = len(win) >= SWING_MIN_BEATS
        if (enough and in_range(win) >= SWING_SHARE) or (song and not (enough and straight(win) >= SWING_SHARE)):
            swing.add(bar)
    # 少于 SWING_MIN_BARS 小节的摇摆段落不算：多为加花引起（MDB Country1 判出两个 1 小节的段落），谱面 Swing / Straight 来回跳也难读
    return {b for a, z in _ranges(swing) if z - a + 1 >= SWING_MIN_BARS for b in range(a - 1, z)}


def _near(ps, grid_step, positions=None):
    """各击点到格距 grid_step（以拍为单位）的细分位置的距离；positions 给定时只看这些位置。"""
    if positions is None:
        return np.abs(ps - np.round(ps / grid_step) * grid_step)
    return np.min(np.abs(ps[:, None] - np.array(positions)[None]), axis=1)


def _beat_unit(ps, swing: bool) -> int:
    """一拍的细分格距。6 连音：拍头外 ≥3 个击点、有击点在 1/6 或 5/6，且全部落在 6 连音位置；
    8 分三连：1/3 位置有击点，且全部落在三连位置（单独的 2/3 反拍可能只是摇摆或拖后，不算三连）。"""
    rest = ps[np.abs(ps) > HEAD]
    if not len(rest):
        return SLOTS_PER_16TH
    # 6 连音至少要拍头外 3 个击点：只有"拍头 + 2/3 + 一个零散击点"时多是摇摆反拍（MDB ModalJazz 初版判出 41 拍，谱面满是三连括号）
    if len(rest) >= 3 and np.any(_near(rest, 0, [1 / 6, 5 / 6]) <= FIT * 0.8) and np.all(_near(ps, 1 / 6) <= FIT):
        return 2
    if np.any(_near(rest, 0, [1 / 3]) <= FIT) and np.all(_near(ps, 1 / 3) <= FIT) \
            and not np.any(_near(rest, 0, [0.25, 0.5]) <= FIT * 0.5):
        return 4
    return SLOTS_PER_16TH


def quantize(hits: DrumHits, grid: Grid):
    """返回 (按 slot 排序的音符列表, 统计信息)。同一格同一鼓件只保留置信度最高的一个。"""
    spb = grid.slots_per_beat
    ternary_ok = spb == 12                         # 6/8 本身即三分，不再细判
    units, swing = {}, set()
    if ternary_ok:
        on = _merged_onsets(hits)
        if len(on):
            beat, phi = _beat_positions(on, grid)
            swing = _swing_bars(beat, phi, grid)
            per_beat = {}
            for b, p in zip(beat, phi):
                per_beat.setdefault(b, []).append(p)
            units = {b: _beat_unit(np.array(ps), b // grid.beats_per_bar in swing) for b, ps in per_beat.items()}

    best, devs = {}, []
    for cls, times in hits.times.items():
        for t, s in zip(times, hits.strength[cls]):
            pos = grid.slot_of(float(t))
            b = int(np.floor(pos / spb + 0.125))
            u = units.get(b, SLOTS_PER_16TH)
            local = pos - b * spb
            if u == SLOTS_PER_16TH and b // grid.beats_per_bar in swing \
                    and SWING_RANGE[0] - 0.02 <= local / spb <= SWING_RANGE[1]:
                local = spb / 2                     # 摇摆反拍 → 平直 8 分反拍
            q = b * spb + int(round(local / u)) * u
            devs.append(abs(float(t) - grid.slot_time(q)) * 1000)
            if (q, cls) not in best or s > best[(q, cls)].strength:
                best[(q, cls)] = Note(q, cls, float(s), unit=u)
    notes = sorted(best.values(), key=lambda n: (n.slot, n.cls))
    kinds = {k: sum(1 for u in units.values() if u == v) for k, v in (("triplet", 4), ("sextuplet", 2))}
    stats = {"dev_median_ms": float(np.median(devs)) if devs else 0.0,
             "dev_p95_ms": float(np.percentile(devs, 95)) if devs else 0.0,
             "swing_bars": _ranges(swing), "tuplet_beats": kinds}
    return notes, stats


def _ranges(bars) -> list:
    """{0, 1, 2, 5} → [[1, 3], [6, 6]]（小节号从 1 起）。"""
    out = []
    for b in sorted(bars):
        if out and b + 1 == out[-1][1] + 1:
            out[-1][1] = int(b) + 1
        else:
            out.append([int(b) + 1, int(b) + 1])
    return out
