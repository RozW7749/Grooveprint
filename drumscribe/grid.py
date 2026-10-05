"""节拍与小节网格（M3）：以 Beat This! 节拍/强拍模型的拍点为骨架，推出速度、拍号、强拍与弱起。

为什么换掉"鼓击点自相关"：测试套件上它的速度只对 1/11（合成）、9/23（真实），节奏越规整越容易选成倍速；
第 1、3 拍也分不清（真实录音强拍命中 21%）。Beat This!（CPJKU，ISMIR 2024，MIT）在同一测试上
速度 10/12、19/23，强拍 F 0.98 / 0.87。旧方法保留为兜底（模型拍点过少时）。详见 log.md。

网格用"拍点序列"表示：恒速时拟合成严格等距；变速时保留逐拍时间。
支持拍号：4/4、3/4、6/8（以 8 分音符为拍，或以附点四分为拍且细分为三连）。
"""
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

CKPT = Path(__file__).resolve().parents[1] / "third_party" / "beat_this" / "final0.ckpt"
STEADY_TOLERANCE = 0.015      # 各段拍长与整体相差都在 1.5% 内 → 视为恒速
MIN_BPM, MAX_BPM = 60, 240


@dataclass
class Grid:
    beats: np.ndarray          # 拍点时间（秒），beats[0] 为第 1 小节起点；已补齐并向两端延伸
    beats_per_bar: int
    slots_per_beat: int        # 每拍几个 16 分格：四分音符为拍 = 4，8 分音符为拍 = 2，附点四分为拍 = 6
    meter: tuple               # (分子, 分母)，写 MIDI 用
    steady: bool               # 是否恒速

    @property
    def bar_start(self) -> float:
        return float(self.beats[0])

    @property
    def slots_per_bar(self) -> int:
        return self.beats_per_bar * self.slots_per_beat

    def quarter_bpm(self, beat_duration: float) -> float:
        """拍长（秒）→ 四分音符 BPM（MIDI 速度以四分音符计）。"""
        return 60 / (beat_duration * 4 / self.slots_per_beat)

    @property
    def bpm(self) -> float:
        """整体速度（四分音符 BPM，取拍长中位数）。"""
        return self.quarter_bpm(float(np.median(np.diff(self.beats))))

    def slot_of(self, t: float) -> float:
        """音频时间 → 网格位置（以 16 分格为单位，可为小数）。超出两端时按端点拍长外推。"""
        b = self.beats
        if t < b[0]:
            return (t - b[0]) / (b[1] - b[0]) * self.slots_per_beat
        i = min(int(np.searchsorted(b, t, side="right")) - 1, len(b) - 2)
        return (i + (t - b[i]) / (b[i + 1] - b[i])) * self.slots_per_beat

    def slot_time(self, slot: float) -> float:
        """网格位置 → 音频时间。"""
        pos = slot / self.slots_per_beat
        i = int(np.clip(np.floor(pos), 0, len(self.beats) - 2))
        return float(self.beats[i] + (pos - i) * (self.beats[i + 1] - self.beats[i]))

    def bar_tempos(self) -> list:
        """每小节的四分音符 BPM（恒速时全相同）。"""
        out = []
        for i in range(0, len(self.beats) - 1, self.beats_per_bar):
            seg = self.beats[i:i + self.beats_per_bar + 1]
            if len(seg) >= 2:
                out.append(self.quarter_bpm((seg[-1] - seg[0]) / (len(seg) - 1)))
        return out


# ---------------- 入口 ----------------
def build_grid(mix: np.ndarray, sr: int, times: dict, duration: float, device: str = "cpu") -> Grid:
    """mix：单声道混音；times：鼓击点（类别 → 秒），用于判断细分（6/8）与确定第 1 小节。"""
    beats, downbeats = _beat_this(mix, sr, device)
    if len(beats) < 8:
        log.warning("  节拍模型拍点过少，退回鼓击点自相关（仅支持恒速 4/4）")
        return _fallback(times, duration)

    beats = _regularize(beats)
    steady, bpm_beat = _steadiness(beats)
    beats_per_bar = _beats_per_bar(beats, downbeats)
    beats_per_bar, slots_per_beat, meter = _interpret_meter(beats, beats_per_bar, times)
    if steady:
        beats = _fit_steady(beats, 60 / bpm_beat, times, 3 if slots_per_beat == 6 else 2)
        anchor = None                                 # 恒速：强拍相位取全曲众数
    else:
        beats, anchor = _bars_from_downbeats(beats, downbeats, beats_per_bar)
        anchor = beats[anchor]                        # 变速：以强拍为锚逐小节构建，相位由锚点给出

    first = min((v.min() for v in times.values() if len(v)), default=beats[0])
    # 向前多延伸两小节：弱起时第 1 小节的强拍可能早于音频开头（test 的第 1 小节起于 -0.505 秒），
    # 下面的保险逻辑还可能再前推一小节
    period = float(np.median(np.diff(beats)))
    beats = _extend(beats, min(first, beats[0]) - (2 * beats_per_bar + 1) * period, duration)
    if anchor is None:
        phase = _downbeat_phase(beats, downbeats, beats_per_bar)
    else:
        phase = int(np.argmin(np.abs(beats - anchor))) % beats_per_bar
    # 第 1 小节：第一个击点所在拍之前最近的强拍。留 0.1 拍容差（小于半个 16 分），击点略早于强拍时
    # 仍量化到第 1 格，不会多出一个空小节；容差过大（曾用 0.3 拍）会把击点量化到第 1 小节之前（负时间）
    first_idx = int(np.searchsorted(beats, first + 0.1 * period, side="right")) - 1
    start = phase + ((first_idx - phase) // beats_per_bar) * beats_per_bar
    grid = Grid(beats[start:], beats_per_bar, slots_per_beat, meter, steady)
    if round(grid.slot_of(first)) < 0:                # 保险：仍会落到第 1 小节之前时，再前推一小节
        start -= beats_per_bar
        grid = Grid(beats[start:], beats_per_bar, slots_per_beat, meter, steady)
    tempos = grid.bar_tempos()
    log.info(f"  节拍模型：{len(beats)} 拍，{meter[0]}/{meter[1]}，"
             + (f"恒速 {grid.bpm:.2f} BPM" if steady else f"变速 {min(tempos):.1f}~{max(tempos):.1f} BPM"))
    return grid


def _beat_this(mix, sr, device):
    from beat_this.inference import Audio2Beats     # 延迟导入：只有用到时才加载模型
    model = Audio2Beats(checkpoint_path=str(CKPT), device=device)
    beats, downbeats = model(mix, sr)
    return np.asarray(beats, float), np.asarray(downbeats, float)


def _regularize(beats):
    """补漏拍（间隔约为 n 倍拍长时均分插入）、删多报的拍（间隔 < 0.6 拍长时去掉后一个）。

    拍长取最近 16 个间隔的中位数（跟随变速），但限制在全曲中位拍长的 0.75~1.33 倍内：
    不加限制时，加花段多报的半拍会把局部拍长拉低，随后正常间隔被当成两拍而插拍，连锁成倍速（A06 150 → 300）。
    """
    overall = float(np.median(np.diff(beats)))
    out = [beats[0]]
    for t in beats[1:]:
        recent = np.diff(out[-17:]) if len(out) >= 3 else np.diff(beats[:17])
        period = float(np.clip(np.median(recent), 0.75 * overall, 1.33 * overall))
        gap = t - out[-1]
        if gap < 0.6 * period:
            continue
        n = int(round(gap / period))
        for _ in range(1, n):
            out.append(out[-1] + gap / n)
        out.append(t)
    return np.array(out)


def _steadiness(beats):
    """在"拍间隔正常"（与中位间隔相差 <20%）的连续段落内各自拟合拍长，按段长加权得整体拍长；
    各段拍长都在整体 ±STEADY_TOLERANCE 内则视为恒速。返回 (是否恒速, 每分钟拍数)。

    演进（spikes/m3_beats.py）：整体按顺序拟合会因漏拍错位；只用中位间隔受 50 帧/秒精度限制；
    按中位拍长一次分配序号会累积误差；逐拍累加序号遇多报的拍会整体偏移。
    """
    d = np.diff(beats)
    period = np.median(d)
    ok = np.abs(d / period - 1) < 0.2
    periods, weights, start = [], [], None
    for i, good in enumerate(np.append(ok, False)):
        if good and start is None:
            start = i
        elif not good and start is not None:
            seg = beats[start:i + 1]
            if len(seg) >= 4:
                periods.append(np.polyfit(np.arange(len(seg)), seg, 1)[0])
                weights.append(len(seg))
            start = None
    overall = float(np.average(periods, weights=weights)) if periods else float(period)
    # 再按 16 拍滑窗检查局部拍长，捕捉突变（如 120 → 140，约一半窗口偏离）。
    # 允许 10% 的窗口偏离：模型在曲尾、静音段偶有乱拍，test2（严格 193）曾因结尾 4/179 个窗口被误判为变速
    local = [np.polyfit(np.arange(17), beats[i:i + 17], 1)[0] for i in range(0, len(beats) - 16, 4)]
    off = sum(abs(p / overall - 1) > STEADY_TOLERANCE for p in local)
    steady = bool(off <= 0.1 * len(local))
    return steady, 60 / overall


def _fit_steady(beats, period, times, subdiv):
    """恒速：生成严格等距的拍点。先对模型拍点做稳健拟合，再有条件地用鼓击点精修。

    模型拍点带系统偏差：test2（193.0）被拟合成 192.6（4 分钟后小节线偏约 0.4 秒，超过一拍），
    相位偏 10~15ms（193 BPM 下量化偏差 95 分位 36ms，逼近半个 16 分音符 39ms）。
    鼓击点贴合"拍长/subdiv"细分网格的程度对拍长极敏感，能精修到 0.01 BPM，但拉丁、摇摆、
    乐队现场式录音的击点本不在均匀网格上，无条件精修时真实录音集强拍命中从 87% 降到 79%。
    故只在精修"让击点明显更贴网格（偏差降 20% 以上）且没有明显偏离模型拍点（中位偏离增加 ≤15ms）"时采用。
    """
    model = _fit_model_beats(beats, period)
    anchor = np.sort(np.concatenate([times.get("BD", []), times.get("SD", [])]))
    if len(anchor) < 20:
        return model
    p0 = float(np.median(np.diff(model)))
    candidates = p0 * (1 + np.linspace(-0.015, 0.015, 301))
    p1 = float(candidates[int(np.argmin([_grid_deviation(anchor, p / subdiv) for p in candidates]))])
    sub = p1 / subdiv
    onset_phase = (np.angle(np.exp(2j * np.pi * anchor / sub).mean()) / (2 * np.pi) * sub) % sub
    phase = onset_phase + np.round((model[0] - onset_phase) / sub) * sub
    refined = phase + np.arange(len(model) + 2) * p1
    better_fit = _grid_deviation(anchor, sub, phase) < 0.8 * _grid_deviation(anchor, p0 / subdiv, model[0])
    near_model = _beat_offset(beats, refined) <= _beat_offset(beats, model) + 0.015
    if better_fit and near_model:
        log.info(f"  拍长经鼓击点精修：{60 / p0:.2f} → {60 / p1:.2f}（每分钟拍数）")
        return refined
    return model


def _beat_offset(beats, grid):
    """模型拍点到等距网格最近拍的中位距离（秒）。"""
    i = np.clip(np.searchsorted(grid, beats), 1, len(grid) - 1)
    return float(np.median(np.minimum(np.abs(beats - grid[i - 1]), np.abs(beats - grid[i]))))


def _grid_deviation(times, step, phase=None):
    """击点到等距网格（步长 step）的中位偏差（秒）；不给相位时自适应取最贴合的相位。"""
    if phase is None:
        phase = (np.angle(np.exp(2j * np.pi * times / step).mean()) / (2 * np.pi) * step) % step
    r = (times - phase) / step
    return float(np.median(np.abs(r - np.round(r))) * step)


def _fit_model_beats(beats, period):
    """对模型拍点做剔除离群点的稳健线性拟合：每轮分配序号、拟合、剔除偏离 >0.1 拍的拍点，共 4 轮。"""
    keep = np.ones(len(beats), bool)
    phase = beats[0]
    for _ in range(4):
        idx = np.round((beats - phase) / period)
        slope, icpt = np.polyfit(idx[keep], beats[keep], 1)
        period, phase = float(slope), float(icpt)
        resid = beats - (phase + np.round((beats - phase) / period) * period)
        keep = np.abs(resid) < 0.1 * period
    idx = np.round((beats - phase) / period)
    return phase + np.arange(idx.min(), idx.max() + 1) * period


def _bars_from_downbeats(beats, downbeats, bpb):
    """变速时以模型的强拍为锚逐小节构建拍点，返回 (新拍点, 第一个锚点在新拍点中的序号)。

    相邻锚点间拍数为 bpb 的整数倍 → 原样采用（倍数 >1 说明漏了强拍）；少于 bpb → 视为多报的强拍，跳过；
    其他 → 该段按 round(拍数 / bpb) 个小节均分重排。这样模型的局部错误只影响局部：
    A10 在变速点附近多报一拍，按全曲众数定相位时前半首整体错一拍。
    """
    idx = sorted({int(np.argmin(np.abs(beats - d))) for d in downbeats})
    if len(idx) < 2:
        return beats, 0
    anchors = [idx[0]]
    for b in idx[1:]:
        if b - anchors[-1] >= bpb:
            anchors.append(b)
    out = list(beats[:anchors[0]])
    for a, b in zip(anchors[:-1], anchors[1:]):
        n = b - a
        if n % bpb == 0:
            out.extend(beats[a:b])
        else:
            k = max(1, round(n / bpb)) * bpb
            out.extend(beats[a] + (beats[b] - beats[a]) * np.arange(k) / k)
    out.extend(beats[anchors[-1]:])
    return np.array(out), anchors[0]


def _beats_per_bar(beats, downbeats):
    """每小节拍数 = 相邻强拍之间拍数的众数（只接受 2、3、4、6，其他按 4）。"""
    idx = [int(np.argmin(np.abs(beats - d))) for d in downbeats]
    counts = [b - a for a, b in zip(idx[:-1], idx[1:]) if b > a]
    bpb = Counter(counts).most_common(1)[0][0] if counts else 4
    return bpb if bpb in (2, 3, 4, 6) else 4


def _downbeat_phase(beats, downbeats, bpb):
    """强拍所在拍序号 mod 每小节拍数 的众数。"""
    idx = [int(np.argmin(np.abs(beats - d))) for d in downbeats]
    return Counter(i % bpb for i in idx).most_common(1)[0][0] if idx else 0


def _triplet_ratio(beats, times):
    """鼓击点落在拍内 1/3、2/3 处的比例，相对落在 1/2 处的比例（>1 表示三连细分为主）。"""
    onsets = np.concatenate([v for v in times.values() if len(v)])
    pos = []
    for t in onsets:
        i = int(np.searchsorted(beats, t, side="right")) - 1
        if 0 <= i < len(beats) - 1:
            pos.append((t - beats[i]) / (beats[i + 1] - beats[i]))
    pos = np.array(pos)
    near = lambda x: np.sum(np.abs(pos - x) < 0.06)
    return (near(1 / 3) + near(2 / 3)) / max(1, near(0.5) + near(0.25) + near(0.75))


def _interpret_meter(beats, bpb, times):
    """把"每小节几拍"换算成拍号与网格细分。返回 (每小节拍数, 每拍 16 分格数, (分子, 分母))。"""
    if bpb == 3:
        return 3, 4, (3, 4)
    if bpb == 6:
        return 6, 2, (6, 8)                          # 模型以 8 分音符为拍（A08 即如此）
    if bpb == 2:
        if _triplet_ratio(beats, times) > 1:
            return 2, 6, (6, 8)                      # 附点四分为拍、三连细分
        log.warning("  模型给出每小节 2 拍且非三连细分，按 4/4 处理（两个半小节合为一小节）")
        return 4, 4, (4, 4)
    return 4, 4, (4, 4)


def _extend(beats, t_from, t_to):
    """按端点拍长向前、向后延伸拍点，覆盖 [t_from, t_to + 一拍]。"""
    head, tail = beats[1] - beats[0], beats[-1] - beats[-2]
    pre = []
    t = beats[0]
    while t > t_from:
        t -= head
        pre.append(t)
    post = []
    t = beats[-1]
    while t < t_to + tail:
        t += tail
        post.append(t)
    return np.concatenate([pre[::-1], beats, post])


# ---------------- 兜底：鼓击点自相关（旧方法，仅恒速 4/4） ----------------
def _fallback(times: dict, duration: float) -> Grid:
    bpm, phase = _estimate_tempo(times, duration)
    beat = 60 / bpm
    downbeat = _choose_downbeat(times, bpm, phase)
    first = min(v.min() for v in times.values() if len(v))
    start = downbeat - np.ceil((downbeat - first + 0.02) / (4 * beat)) * 4 * beat
    beats = start + np.arange(int((duration - start) / beat) + 2) * beat
    return Grid(beats, 4, 4, (4, 4), True)


def _estimate_tempo(times: dict, duration: float):
    """返回 (BPM, 8 分网格相位秒)。先自相关得候选，再在第一候选 ±3% 内做恒速拟合。"""
    train = np.zeros(int(duration * 100) + 1)
    for t in times.values():
        train[np.clip((t * 100).astype(int), 0, len(train) - 1)] = 1
    ac = np.correlate(train, train, "full")[len(train) - 1:]
    lags = np.arange(int(6000 / MAX_BPM), int(6000 / MIN_BPM) + 1)
    best = 6000 / lags[int(np.argmax(ac[lags]))]
    anchor = np.sort(np.concatenate([times["BD"], times["SD"]]))
    search = np.arange(best * 0.97, best * 1.03, 0.01)
    bpm = float(search[int(np.argmin([_fit(anchor, b)[1] for b in search]))])
    return bpm, _fit(anchor, bpm)[0]


def _fit(times, bpm):
    """返回 (8 分网格相位秒, 击点距网格的中位偏差 ms)。"""
    e8 = 30 / bpm
    phase = (np.angle(np.exp(2j * np.pi * times / e8).mean()) / (2 * np.pi) * e8) % e8
    r = (times - phase) / e8
    return phase, float(np.median(np.abs(r - np.round(r))) * e8 * 1000)


def _choose_downbeat(times: dict, bpm: float, phase: float) -> float:
    """8 种半拍偏移打分：正拍击点多、军鼓在 2/4 拍、底鼓在第 1 拍。第 1、3 拍难区分。"""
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
    return phase + max(scores)[1] * e8
