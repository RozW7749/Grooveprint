"""测速与小节网格（M3 最小版）：从鼓击点推出速度和小节起点。

当前假设：全曲恒速、全曲 4/4（test、test2 均验证恒速）。变速与 3/4、6/8 识别留给正式 M3。

为什么不用通用测速（librosa 等）：它偏好 120 BPM 附近，test2（193 BPM）被测成一半（95.7）。
直接对鼓击点做自相关，193 排第一、96.8 排第二，能可靠排除半速。详见 log.md。
"""
import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

MIN_BPM, MAX_BPM = 60, 240


@dataclass
class Grid:
    bpm: float
    bar_start: float          # 第 1 小节起点（秒）；早于音频开头时为负
    beats_per_bar: int = 4

    @property
    def beat(self) -> float:
        return 60 / self.bpm

    @property
    def bar(self) -> float:
        return self.beat * self.beats_per_bar


def build_grid(times: dict, duration: float) -> Grid:
    """times：类别 → 击点时间数组（需含 BD、SD）。"""
    bpm, phase = estimate_tempo(times, duration)
    downbeat = choose_downbeat(times, bpm, phase)
    grid = Grid(bpm, downbeat)
    # 往前推到不晚于第一个击点：第一个强拍前的音符落入补齐成整小节的弱起小节
    first = min(v.min() for v in times.values() if len(v))
    grid.bar_start = downbeat - np.ceil((downbeat - first + 0.02) / grid.bar) * grid.bar
    return grid


def estimate_tempo(times: dict, duration: float):
    """返回 (BPM, 8 分网格相位秒)。先自相关得候选，再在第一候选 ±3% 内做恒速拟合。"""
    train = np.zeros(int(duration * 100) + 1)
    for t in times.values():
        train[np.clip((t * 100).astype(int), 0, len(train) - 1)] = 1
    ac = np.correlate(train, train, "full")[len(train) - 1:]
    lags = np.arange(int(6000 / MAX_BPM), int(6000 / MIN_BPM) + 1)
    cands = []
    for lag in lags[np.argsort(ac[lags])[::-1]]:
        bpm = 6000 / lag
        if all(abs(bpm - c) / c > 0.03 for c in cands):
            cands.append(bpm)
        if len(cands) == 3:
            break
    log.info("  自相关候选速度：" + " / ".join(f"{c:.1f}" for c in cands))

    anchor = np.sort(np.concatenate([times["BD"], times["SD"]]))
    search = np.arange(cands[0] * 0.97, cands[0] * 1.03, 0.01)
    bpm = float(search[int(np.argmin([_fit(anchor, b)[1] for b in search]))])
    phase, dev = _fit(anchor, bpm)
    log.info(f"  恒速拟合 {bpm:.2f} BPM（底鼓+军鼓距 8 分网格中位偏差 {dev:.1f} ms）")

    local = []
    for lo in range(0, int(duration), 30):
        seg = anchor[(anchor >= lo) & (anchor < lo + 30)]
        if len(seg) >= 20:
            local.append(float(search[int(np.argmin([_fit(seg, b)[1] for b in search[::5]])) * 5]))
    if local and max(abs(x - bpm) for x in local) > 0.01 * bpm:
        log.warning(f"  分段速度波动超过 1%（{min(local):.1f}~{max(local):.1f}），恒速假设可能不成立")
    return bpm, phase


def _fit(times, bpm):
    """返回 (8 分网格相位秒, 击点距网格的中位偏差 ms)。"""
    e8 = 30 / bpm
    phase = (np.angle(np.exp(2j * np.pi * times / e8).mean()) / (2 * np.pi) * e8) % e8
    r = (times - phase) / e8
    return phase, float(np.median(np.abs(r - np.round(r))) * e8 * 1000)


def choose_downbeat(times: dict, bpm: float, phase: float) -> float:
    """在 8 种半拍偏移中打分，返回某个小节起点（秒）。

    一小节 8 个 8 分格，偶数格为正拍。规则：正拍击点多于反拍；军鼓在 2、4 拍；底鼓在第 1 拍（其次第 3 拍）。
    已知局限：第 1 拍与第 3 拍难以区分（test2 上两者得分 485 vs 483），需正式 M3 用强拍模型解决。
    """
    e8 = 30 / bpm
    idx = {c: np.round((t - phase) / e8).astype(int) for c, t in times.items()}
    scores = []
    for k in range(8):
        pos = {c: (i - k) % 8 for c, i in idx.items()}
        allpos = np.concatenate(list(pos.values()))
        score = (0.25 * (np.sum(allpos % 2 == 0) - np.sum(allpos % 2 == 1))
                 + np.sum(np.isin(pos["SD"], [2, 6])) - 0.5 * np.sum(np.isin(pos["SD"], [0, 4]))
                 + np.sum(pos["BD"] == 0) + 0.5 * np.sum(pos["BD"] == 4))
        scores.append((float(score), k))
    scores.sort(reverse=True)
    (s1, k1), (s2, _) = scores[0], scores[1]
    if s1 - s2 < 0.02 * abs(s1):
        log.warning(f"  强拍判断把握不大（前两名得分 {s1:.0f} vs {s2:.0f}），小节线可能整体错开两拍")
    return phase + k1 * e8
