"""节拍与小节网格（M3）：以 Beat This! 的强拍为骨架，按"小节"确定速度与变速，拍号全曲统一判断。

为什么用 Beat This!：测试套件上旧的"鼓击点自相关"速度只对 1/11（合成）、9/23（真实），第 1、3 拍分不清。
为什么以小节而非拍为单位：模型的强拍很稳定，但"一拍多长"会在段落间跳层级——test3（6/8，小节 1.86 秒）
里模型的拍时而是 8 分音符（193）、时而四分（97）、时而附点四分（65），按拍判断会被误判成变速。
所以：小节长度来自强拍间隔；每小节几拍、拍号全曲只判一次（结合鼓的节奏型）；拍点在每小节内均匀生成。

变速灵敏度刻意调低（用户要求）：常见情况是全曲恒速，或衔接、结尾个别小节有速度变化。
  - 4 小节滑窗的小节长有 ≥85% 在全曲中位 ±3% 内 → 全曲恒速
  - 否则分段：只有持续 ≥4 小节、偏离当前段 >3% 才另起一段；结尾段可短于 4 小节（渐慢）
支持拍号：4/4、3/4、6/8。模型强拍过少时退回旧的鼓击点自相关（仅恒速 4/4）。详见 log.md。
"""
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

CKPT = Path(__file__).resolve().parents[1] / "third_party" / "beat_this" / "final0.ckpt"
TEMPO_TOLERANCE = 0.03        # 小节长偏离 ±3% 以内视为同一速度
STEADY_SHARE = 0.85           # ≥85% 的窗口在容差内 → 全曲恒速
MIN_SEGMENT_BARS = 4          # 变速段至少持续的小节数（结尾段除外）
MIN_BPM, MAX_BPM = 60, 240
MAX_QUARTER_BPM = 200         # 四分音符速度超过此值视为把半小节当成了小节（test2 的 193 仍在范围内）
QUARTERS_PER_BAR = {"4/4": 4, "3/4": 3, "6/8": 3}

# 网格单位（格）= 1/12 个四分音符：16 分音符 = 3 格、8 分三连 = 4 格、6 连音（16 分三连）= 2 格（M8）
SLOTS_PER_QUARTER = 12
SLOTS_PER_16TH = 3
# 拍号 → (每小节拍数, 每拍格数, (分子, 分母), 每小节 8 分音符数)
METERS = {"4/4": (4, 12, (4, 4), 8), "3/4": (3, 12, (3, 4), 6), "6/8": (6, 6, (6, 8), 6)}


@dataclass
class Grid:
    beats: np.ndarray          # 拍点时间（秒），beats[0] 为第 1 小节起点；已补齐并向两端延伸
    beats_per_bar: int
    slots_per_beat: int        # 每拍格数：四分音符为拍 = 12，8 分音符为拍（6/8）= 6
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
        return 60 / (beat_duration * SLOTS_PER_QUARTER / self.slots_per_beat)

    @property
    def bpm(self) -> float:
        """整体速度（四分音符 BPM，取拍长中位数）。"""
        return self.quarter_bpm(float(np.median(np.diff(self.beats))))

    def slot_of(self, t: float) -> float:
        """音频时间 → 网格位置（格，可为小数）。超出两端时按端点拍长外推。"""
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
    """mix：单声道混音；times：鼓击点（类别 → 秒），用于判断拍号、精修速度、确定第 1 小节。"""
    beats, downbeats = _beat_this(mix, sr, device)
    downbeats = _dedupe(downbeats)
    if len(downbeats) < 4 or len(beats) < 8:
        log.warning("  节拍模型强拍过少，退回鼓击点自相关（仅支持恒速 4/4）")
        return _fallback(times, duration)

    interval = _base_interval(downbeats)
    meter = _choose_meter(beats, downbeats, interval, times)
    bpb, spb, sig, eighths = METERS[meter]
    # 小节长：模型的强拍层级也会跳（Zeppelin、LatinJazz 有段落每半小节甚至每拍报一个强拍）。
    # 每间隔只有 2 拍的 4/4，或推出的四分音符速度超过 MAX_QUARTER_BPM，都说明间隔只是半小节 → 加倍
    bar = interval
    if meter == "4/4" and _beats_per_interval(beats, downbeats, interval) == 2:
        bar *= 2
    while 60 * QUARTERS_PER_BAR[meter] / bar > MAX_QUARTER_BPM:
        bar *= 2
    downbeats = _consistent_downbeats(downbeats, bar, times)
    interval = bar

    idx = _bar_indices(downbeats, interval)
    steady = _is_steady(idx, downbeats)
    segments = None if steady else _tempo_segments(idx, downbeats)
    if segments is not None and len(segments) == 1:
        steady = True                 # 只分出一段 = 恒速（短曲窗口少，恒速判断可能不成立，如 Zeppelin 仅 9 个强拍）
    if steady:
        starts = _steady_bars(idx, downbeats, times, eighths)
    else:
        starts = _segmented_bars(segments, idx)

    first = min((v.min() for v in times.values() if len(v)), default=starts[0])
    starts = _extend(starts, first - 2 * interval, duration + interval)
    beats = _beats_from_bars(starts, bpb)
    # 第 1 小节：第一个击点所在拍之前最近的强拍（0.1 拍容差：略早于强拍的击点仍量化到第 1 格，不多出空小节）
    beat_len = float(np.median(np.diff(beats)))
    bar_i = max(int(np.searchsorted(starts, first + 0.1 * beat_len, side="right")) - 1, 0)
    grid = Grid(beats[bar_i * bpb:], bpb, spb, sig, steady)
    if bar_i > 0 and round(grid.slot_of(first)) < 0:          # 保险：仍会落到第 1 小节之前时，再前推一小节
        grid = Grid(beats[(bar_i - 1) * bpb:], bpb, spb, sig, steady)
    tempos = grid.bar_tempos()
    log.info(f"  节拍模型：{meter}，" + (f"恒速 {grid.bpm:.2f} BPM" if steady else
                                         f"变速 {min(tempos):.1f}~{max(tempos):.1f} BPM"))
    return grid


def _beat_this(mix, sr, device):
    from beat_this.inference import Audio2Beats     # 延迟导入：只有用到时才加载模型
    model = Audio2Beats(checkpoint_path=str(CKPT), device=device)
    beats, downbeats = model(mix, sr)
    return np.asarray(beats, float), np.asarray(downbeats, float)


# ---------------- 小节长度与序号 ----------------
def _dedupe(d):
    """去掉与前一个强拍距离过近（< 中位间隔的一半）的强拍。"""
    if len(d) < 2:
        return d
    med = np.median(np.diff(d))
    out = [d[0]]
    for t in d[1:]:
        if t - out[-1] >= 0.5 * med:
            out.append(t)
    return np.array(out)


def _base_interval(d):
    """强拍间隔的基本单位：间隔为 k 倍（漏了强拍）时按 k 折算后取中位数。"""
    diffs = np.diff(d)
    base = np.median(diffs)
    k = np.maximum(1, np.round(diffs / base))
    return float(np.median(diffs / k))


def _bar_indices(d, interval):
    """给每个强拍分配小节序号（逐个累加，漏掉的强拍按整数倍跳过）。"""
    return np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(d) / interval)))]).astype(int)


def _beats_per_interval(beats, d, interval):
    """相邻强拍（间隔约为一个单位）之间模型给出的拍数的众数。"""
    counts = [int(np.sum((beats >= a - 0.03) & (beats < b - 0.03)))
              for a, b in zip(d[:-1], d[1:]) if abs((b - a) / interval - 1) < 0.2]
    return Counter(counts).most_common(1)[0][0] if counts else 0


def _consistent_downbeats(d, bar, times):
    """从模型强拍中挑出一条"相邻间隔约为一小节或其整数倍"的链，剔除半小节、错位的强拍。

    间隔在 0.8~1.25 小节内视为下一小节（允许真实变速，如 A10 的 120 → 140，局部小节长随链更新；
    曾用 0.75~1.33，LatinJazz 中 0.75 小节的错位强拍混入，造出一段假的 146.7 BPM）；
    更长的间隔须接近整数倍（漏报的强拍）。从前 8 个强拍分别起链，取最长的；一样长时取底鼓更多落在强拍上的。
    """
    bd = np.asarray(times.get("BD", []))
    best, best_score = d, (-1, -1)
    for s in range(min(8, len(d))):
        kept, recent = [d[s]], [bar]
        for t in d[s + 1:]:
            local = float(np.clip(np.median(recent[-4:]), 0.75 * bar, 1.33 * bar))
            r = (t - kept[-1]) / local
            if 0.8 <= r <= 1.25:
                recent.append(t - kept[-1])
                kept.append(t)
            elif r > 1.25 and abs(r - round(r)) <= 0.12 * round(r):
                recent.append((t - kept[-1]) / round(r))
                kept.append(t)
        on_kick = sum(np.min(np.abs(bd - t)) < 0.06 for t in kept) if len(bd) else 0
        if (len(kept), on_kick) > best_score:
            best, best_score = np.array(kept), (len(kept), on_kick)
    if len(best) < len(d):
        log.info(f"  强拍筛选：保留 {len(best)}/{len(d)} 个（其余为半小节或错位）")
    return best


# ---------------- 拍号 ----------------
def _bar_positions(times, classes, d, interval):
    """指定鼓件的击点在"强拍间隔"中的相对位置（0~1）。"""
    onsets = np.concatenate([np.asarray(times.get(c, [])) for c in classes])
    pos = []
    for t in onsets:
        i = int(np.searchsorted(d, t, side="right")) - 1
        if 0 <= i and t - d[i] < interval * 1.02:
            pos.append(((t - d[i]) / interval) % 1)
    return np.array(pos)


def _choose_meter(beats, d, interval, times):
    """全曲统一判断拍号。

    先分二拍子类 / 三拍子类：底鼓+军鼓落在小节 1/6、1/3、2/3、5/6 处（三分）还是 1/8、1/4、3/8、5/8、3/4、7/8 处（二分）。
    （只看底鼓和军鼓：镲片常有 16 分，6/8 的 16 分也会落在 1/4、3/4。）
    三拍子类再分 3/4 / 6/8：6/8 的军鼓在小节正中（第二个附点拍），3/4 的军鼓在第 2、3 拍（1/3、2/3）。
    鼓的证据不足时参考模型每个强拍间隔给出的拍数（3 → 3/4；2、6 → 6/8；其他 → 4/4）。
    """
    pos = _bar_positions(times, ("BD", "SD"), d, interval)
    near = lambda pts: sum(np.sum(np.abs(pos - p) < 0.025) for p in pts)
    triple = near((1 / 6, 1 / 3, 2 / 3, 5 / 6))
    duple = near((1 / 8, 1 / 4, 3 / 8, 5 / 8, 3 / 4, 7 / 8))
    model = _beats_per_interval(beats, d, interval)
    # 计时镲片复核：三拍子的计时镲片落在小节 1/3、2/3（每拍），四拍子落在 1/4、3/4；容差收紧到 0.012 小节。
    # 爵士华尔兹（test4）的底鼓 / 军鼓多在摇摆反拍（小节 0.22、0.56、0.89），贴近二分位置被判为 4/4；
    # 镲片 1/3+2/3 处 63 个、1/4+3/4 处 1 个。测试套件与 test~test3 共 39 首中仅此一首触发。
    cym = _bar_positions(times, ("HH", "CY"), d, interval)
    tight = lambda pts: sum(int(np.sum(np.abs(cym - p) < 0.012)) for p in pts)
    cym3, cym4 = tight((1 / 3, 2 / 3)), tight((1 / 4, 3 / 4))
    if cym3 >= 20 and 8 * cym4 <= cym3 and not triple > 1.5 * duple:
        log.info(f"  拍号依据：计时镲片在小节 1/3、2/3 处 {cym3} vs 1/4、3/4 处 {cym4} → 三拍子类")
        triple, duple = max(triple, 8), 0
    if triple > 1.5 * duple and triple >= 8:
        sd = _bar_positions(times, ("SD",), d, interval)
        mid = np.sum(np.abs(sd - 0.5) < 0.025)
        two_three = np.sum(np.abs(sd - 1 / 3) < 0.025) + np.sum(np.abs(sd - 2 / 3) < 0.025)
        if mid != two_three:
            meter = "6/8" if mid > two_three else "3/4"
        else:
            meter = "3/4" if model == 3 else "6/8"
        log.info(f"  拍号依据：底鼓/军鼓三分位置 {triple} vs 二分位置 {duple}；军鼓在正中 {mid} vs 第 2/3 拍 {two_three}")
        return meter
    if duple > 1.5 * triple and duple >= 8:
        log.info(f"  拍号依据：底鼓/军鼓二分位置 {duple} vs 三分位置 {triple}")
        return "4/4"
    log.info(f"  拍号依据：鼓的证据不足（三分 {triple} / 二分 {duple}），按模型每小节 {model} 拍")
    return {3: "3/4", 2: "6/8", 6: "6/8"}.get(model, "4/4")


# ---------------- 速度：恒速 / 分段 ----------------
def _local_bar_lengths(idx, d, span=4):
    """以 span 小节为窗的局部小节长（窗内强拍对序号做线性拟合）。"""
    out = []
    for i in range(len(d)):
        sel = (idx >= idx[i]) & (idx <= idx[i] + span)
        if sel.sum() >= 3:
            out.append(float(np.polyfit(idx[sel], d[sel], 1)[0]))
    return np.array(out)


def _is_steady(idx, d):
    local = _local_bar_lengths(idx, d)
    med = np.median(local)
    share = np.mean(np.abs(local / med - 1) <= TEMPO_TOLERANCE)
    return bool(share >= STEADY_SHARE)


def _robust_fit(x, y, tol):
    """剔除离群点的线性拟合（4 轮，剔除残差 > tol 的点）。返回 (斜率, 截距)。"""
    keep = np.ones(len(x), bool)
    for _ in range(4):
        slope, icpt = np.polyfit(x[keep], y[keep], 1)
        keep = np.abs(y - (icpt + slope * x)) < tol
        if keep.sum() < 3:
            break
    return float(slope), float(icpt)


def _steady_bars(idx, d, times, eighths):
    """全曲恒速：对强拍做稳健拟合得到小节长与相位，再有条件地用鼓击点精修。

    模型拍点/强拍带系统偏差：test2（193.0）模型拟合为 192.6，4 分钟后小节线偏约 0.4 秒；相位偏 10~15ms。
    底鼓+军鼓贴合 8 分网格的程度对小节长极敏感，可精修到 0.01 BPM；但拉丁、摇摆、现场式录音的击点不在均匀网格上，
    无条件精修时真实录音集强拍命中从 87% 降到 79%。故只在"击点贴网格的偏差降 20% 以上、
    且网格与模型强拍的中位偏离增加 ≤15ms"时采用。
    """
    bar, phase = _robust_fit(idx.astype(float), d, 0.1 * np.median(np.diff(d)))
    n = np.arange(idx.min(), idx.max() + 1)
    model = phase + n * bar
    anchor = np.sort(np.concatenate([times.get("BD", []), times.get("SD", [])]))
    if len(anchor) < 20:
        return model
    candidates = bar * (1 + np.linspace(-0.015, 0.015, 301))
    best = float(candidates[int(np.argmin([_grid_deviation(anchor, b / eighths) for b in candidates]))])
    sub = best / eighths
    onset_phase = (np.angle(np.exp(2j * np.pi * anchor / sub).mean()) / (2 * np.pi) * sub) % sub
    p1 = onset_phase + np.round((phase - onset_phase) / sub) * sub
    refined = p1 + n * best
    better_fit = _grid_deviation(anchor, sub, p1) < 0.8 * _grid_deviation(anchor, bar / eighths, phase)
    near_model = _offset(d, refined) <= _offset(d, model) + 0.015
    if better_fit and near_model:
        log.info(f"  小节长经鼓击点精修：{bar:.4f} → {best:.4f} 秒")
        return refined
    return model


def _tempo_segments(idx, d):
    """按小节长分段，返回每段 (小节长, 相位, 起始小节序号)。只有持续 ≥MIN_SEGMENT_BARS 小节、
    偏离当前段 >3% 才另起一段；结尾若偏离（如渐慢）可短于该长度。"""
    local = _local_bar_lengths(idx, d, span=2)
    local = np.array([np.median(local[max(0, i - 2):i + 3]) for i in range(len(local))])   # 5 点中值平滑
    n = len(local)
    cuts, ref, i = [0], float(np.median(local[:MIN_SEGMENT_BARS])), 0
    while i < n:
        if abs(local[i] / ref - 1) <= TEMPO_TOLERANCE:
            i += 1
            continue
        j = i                                   # 连续偏离当前段速度的一串小节
        while j < n and abs(local[j] / ref - 1) > TEMPO_TOLERANCE:
            j += 1
        if j - i >= MIN_SEGMENT_BARS or j == n:  # 足够长，或一直持续到结尾（渐慢等）→ 另起一段
            if i > cuts[-1]:
                cuts.append(i)
            ref = float(np.median(local[i:j]))
        i = j
    cuts.append(len(d))

    segments = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        x, y = idx[a:b].astype(float), d[a:b]
        if len(x) >= 3:
            bar, phase = _robust_fit(x, y, 0.1 * float(np.median(np.diff(y))))
        else:
            bar = float(np.median(local[a:b]))
            phase = float(y[0] - x[0] * bar)
        segments.append((bar, phase, int(idx[a])))
    return segments


def _segmented_bars(segments, idx):
    """变速：各段按自身拟合生成小节线。段间在两条拟合线最接近处（切分点前后 3 小节内）切换，
    使交界平滑——直接在检测到的切分点切换时，A10 的交界小节被拉长成 104.5 BPM（比前后两段都慢）。"""
    switch = [segments[0][2]]
    for (b0, p0, _), (b1, p1, k1) in zip(segments[:-1], segments[1:]):
        ks = np.arange(max(switch[-1] + 1, k1 - 3), k1 + 4)
        switch.append(int(ks[np.argmin(np.abs((p0 + ks * b0) - (p1 + ks * b1)))]))
    switch.append(int(idx[-1]) + 1)
    starts = []
    for (bar, phase, _), a, b in zip(segments, switch[:-1], switch[1:]):
        for k in range(a, b):
            t = phase + k * bar
            if not starts or t > starts[-1] + 0.5 * bar:
                starts.append(t)
    log.info(f"  变速分段：{len(segments)} 段，分别起于第 {[s + 1 for s in switch[:-1]]} 小节（按模型强拍计），"
             f"速度 {[round(60 * 4 / s[0], 1) for s in segments]}（按 4 拍/小节折算）")
    return np.array(starts)


def _offset(d, grid):
    """模型强拍到网格最近小节线的中位距离（秒）。"""
    i = np.clip(np.searchsorted(grid, d), 1, len(grid) - 1)
    return float(np.median(np.minimum(np.abs(d - grid[i - 1]), np.abs(d - grid[i]))))


def _grid_deviation(times, step, phase=None):
    """击点到等距网格（步长 step）的中位偏差（秒）；不给相位时自适应取最贴合的相位。"""
    if phase is None:
        phase = (np.angle(np.exp(2j * np.pi * times / step).mean()) / (2 * np.pi) * step) % step
    r = (times - phase) / step
    return float(np.median(np.abs(r - np.round(r))) * step)


# ---------------- 由小节线生成拍点 ----------------
def _extend(starts, t_from, t_to):
    """按端点小节长向前、向后延伸小节线，覆盖 [t_from, t_to]。"""
    head, tail = starts[1] - starts[0], starts[-1] - starts[-2]
    pre, t = [], starts[0]
    while t > t_from:
        t -= head
        pre.append(t)
    post, t = [], starts[-1]
    while t < t_to:
        t += tail
        post.append(t)
    return np.concatenate([pre[::-1], starts, post])


def _beats_from_bars(starts, bpb):
    """每小节内均匀生成 bpb 拍，最后补上末小节线。"""
    beats = [s + (e - s) * k / bpb for s, e in zip(starts[:-1], starts[1:]) for k in range(bpb)]
    return np.array(beats + [starts[-1]])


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
    bpm = float(search[int(np.argmin([_grid_deviation(anchor, 30 / b) for b in search]))])
    step = 30 / bpm
    return bpm, (np.angle(np.exp(2j * np.pi * anchor / step).mean()) / (2 * np.pi) * step) % step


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
