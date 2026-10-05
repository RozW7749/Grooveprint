"""用参考谱评估转写结果：两者都换算到 16 分格，逐格比对。

- 逐类 F 值：同一格同一鼓件即算命中（16 分格 ≈ PRD V5 的 ±50ms 容差在常见速度下的量级）
- V4 正确率：参考有音符的小节中，BD / SD / HH 三者的格位置与参考完全一致的比例。
  另给出按拍统计，以及"镲片合并"（HH 与 CY 视为同一类，不计踩镲/吊镲/ride 混淆）的口径
参考谱与转写须同速度（录音跟节拍器时成立）；二者的整体错位用整数格偏移自动对齐。
"""
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import mido
import numpy as np

from .kit import FAMILIES as CLASSES
from .kit import FAMILY_OF, GM_TO_FAMILY as GM_TO_CLASS   # 大类比对：ride 归入 CY，开/闭/踏镲归入 HH（同 ADTOF）
from .kit import GM_TO_SUB

MUSESCORE = r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"
V4_CLASSES = ("BD", "SD", "HH")
SUB_FAMILIES = ("HH", "CY", "TT")   # 有细分类别的大类


def load_slots(path):
    """读 MIDI（或用 MuseScore 先把 .mscz 转成 MIDI，反复记号会被展开）。

    返回 (slot → 鼓件集合, 每小节格数, 速度, 拍号字符串如 "6/8")。
    """
    path = Path(path)
    if path.suffix.lower() == ".mscz":
        with tempfile.TemporaryDirectory() as tmp:
            mid = Path(tmp) / "ref.mid"
            subprocess.run([MUSESCORE, "-o", str(mid), str(path)], capture_output=True, check=True)
            return load_slots(mid)
    mf = mido.MidiFile(str(path))
    slots, unknown = defaultdict(set), set()
    numer, denom, bpm = 4, 4, None
    for track in mf.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "time_signature" and tick == 0:
                numer, denom = msg.numerator, msg.denominator
            elif msg.type == "set_tempo" and bpm is None:
                bpm = mido.tempo2bpm(msg.tempo)
            elif msg.type == "note_on" and msg.velocity > 0:
                cls = GM_TO_CLASS.get(msg.note)
                if cls:
                    slots[round(tick * 4 / mf.ticks_per_beat)].add(cls)
                else:
                    unknown.add(msg.note)
    if unknown:
        print(f"注意：{path.name} 中有未归类的音符号 {sorted(unknown)}，已忽略")
    return dict(slots), numer * 16 // denom, bpm, f"{numer}/{denom}"


def beat_slots(meter: str) -> int:
    """一拍占几个 16 分格：复拍子（6/8、9/8、12/8）一拍 = 附点四分 = 6 格，其余按分母。"""
    numer, denom = map(int, meter.split("/"))
    return 6 if denom == 8 and numer % 3 == 0 else 16 // denom


def best_offset(ref, est, max_shift=64):
    """找使底鼓+军鼓命中最多的整数格偏移（est 的格号 + 偏移 = ref 的格号）。"""
    def hits(shift):
        return sum(len(est[s] & ref.get(s + shift, set()) & {"BD", "SD"}) for s in est)
    return max(range(-max_shift, max_shift + 1), key=hits)


def compare(ref, est, slots_per_bar, offset=None, beat_unit=4):
    if offset is None:
        offset = best_offset(ref, est)
    est = {s + offset: c for s, c in est.items()}
    result = {"offset": offset}
    for cls in CLASSES:
        r = {s for s, c in ref.items() if cls in c}
        e = {s for s, c in est.items() if cls in c}
        tp = len(r & e)
        result[cls] = {"tp": tp, "fp": len(e - r), "fn": len(r - e),
                       "f": 2 * tp / (len(r) + len(e)) if r or e else 1.0}
    tp = sum(result[c]["tp"] for c in CLASSES)
    fp = sum(result[c]["fp"] for c in CLASSES)
    fn = sum(result[c]["fn"] for c in CLASSES)
    result["all"] = {"tp": tp, "fp": fp, "fn": fn, "f": 2 * tp / (2 * tp + fp + fn)}

    # V4 的四种口径：按小节 / 按拍 × 严格（BD/SD/HH）/ 镲片合并（BD/SD/HH∪CY，忽略踩镲、吊镲、ride 之间的混淆）
    merged = lambda d: {s: ({"CYM"} if c & {"HH", "CY"} else set()) | (c & {"BD", "SD"}) for s, c in d.items()}
    for key, unit, r, e, classes in (("v4", slots_per_bar, ref, est, V4_CLASSES),
                                     ("v4_beat", beat_unit, ref, est, V4_CLASSES),
                                     ("v4_merged", slots_per_bar, merged(ref), merged(est), ("BD", "SD", "CYM")),
                                     ("v4_beat_merged", beat_unit, merged(ref), merged(est), ("BD", "SD", "CYM"))):
        result[key] = _segment_accuracy(r, e, unit, slots_per_bar, classes)
    return result


def _segment_accuracy(ref, est, unit, slots_per_bar, classes):
    """把参考谱有音符的小节切成长度为 unit 格的段，统计指定鼓件在段内完全一致的比例。"""
    bars = sorted({s // slots_per_bar for s in ref})
    ok = total = 0
    for b in bars:
        for lo in range(b * slots_per_bar, (b + 1) * slots_per_bar, unit):
            total += 1
            ok += all({s for s in range(lo, lo + unit) if c in ref.get(s, ())} ==
                      {s for s in range(lo, lo + unit) if c in est.get(s, ())} for c in classes)
    return {"ok": ok, "bars": total, "rate": ok / total if total else 1.0}


def match_pairs(ref, est, tol=0.05):
    """按时间（秒）一一配对两组击点，容差 ±tol，返回配对的 (参考序号, 输出序号) 列表。两组都需已排序。"""
    i = j = 0
    pairs = []
    while i < len(ref) and j < len(est):
        d = est[j] - ref[i]
        if abs(d) <= tol:
            pairs.append((i, j))
            i += 1
            j += 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return pairs


def match_onsets(ref, est, tol=0.05):
    """配对命中数。"""
    return len(match_pairs(ref, est, tol))


def sub_confusion(ref, est, tol=0.05):
    """细分类别评估：ref、est 为 [(秒, 细分类别)]。在每个大类内按时间配对（大类已对上），
    统计细分类别的混淆计数 {大类: {(参考细分, 输出细分): 次数}}。"""
    out = {}
    for fam in SUB_FAMILIES:
        r = sorted((t, s) for t, s in ref if FAMILY_OF[s] == fam)
        e = sorted((t, s) for t, s in est if FAMILY_OF[s] == fam)
        conf = defaultdict(int)
        for i, j in match_pairs(np.array([t for t, _ in r]), np.array([t for t, _ in e]), tol):
            conf[(r[i][1], e[j][1])] += 1
        out[fam] = dict(conf)
    return out


def gm_events_to_subs(events):
    """[(秒, GM 音符号)] → [(秒, 细分类别)]，未归类的音符号丢弃。"""
    return [(t, GM_TO_SUB[n]) for t, n in events if n in GM_TO_SUB]


def format_result(res, label=""):
    lines = [f"{label}格偏移 {res['offset']:+d}",
             f"  {'':<4}{'F':>6}{'命中':>6}{'多音':>6}{'丢音':>6}"]
    for cls in CLASSES + ("all",):
        r = res[cls]
        lines.append(f"  {cls:<4}{r['f']:>6.3f}{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}")
    lines.append("  V4（BD/SD/HH 完全一致）        按小节            按拍")
    for label, bar_key, beat_key in (("严格", "v4", "v4_beat"), ("镲片合并", "v4_merged", "v4_beat_merged")):
        b, t = res[bar_key], res[beat_key]
        lines.append(f"    {label:<10}{b['ok']:>8}/{b['bars']:<4} {b['rate']:>6.1%}{t['ok']:>8}/{t['bars']:<4} {t['rate']:>6.1%}")
    return "\n".join(lines)
