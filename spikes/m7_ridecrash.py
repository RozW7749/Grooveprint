"""M7 试验（spike）：ride / crash 判定改用"击点新增能量"，避免前一记 crash 的余音盖住后面的击打。

用法：python spikes/m7_ridecrash.py
背景（用户精听 test3re4）：第 58 小节第 1 拍 crash 之后的 ride 都被判为 crash；第 124 小节起 ride 节奏型中
用 crash 加花的全被判为 ride。原因：比较的是击点附近 ride 轨与 crash 轨的总能量，crash 余音长、能量大，
之后约一小节内的 ride 击打都被它盖住；而密集段落（计时）一律判 ride，除非在小节第一拍。
做法：用已有输出 MIDI 的吊镲类音符（大类不变），重新计算细类，与参考比对 ride / crash 正确率。
  指标：tot = 现行（窗口内总能量）；inc = 击点后能量减去击点前能量（只看新增部分）
  规则：cur = 现行密度规则；acc = 密集段落中明显像 crash 的不论位置都判 crash（加花）
"""
import json
import sys
from collections import Counter
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "spikes"))
sys.path.insert(0, str(ROOT / "tests"))
from drumscribe.drumsep import STEMS  # noqa: E402
from drumscribe.evaluate import gm_events_to_subs  # noqa: E402
from drumscribe.kit import FAMILY_OF, GM_TO_SUB  # noqa: E402
from run_suite import MDB, MDB_SUB, midi_events  # noqa: E402

SR = 44100
DENSE_PER_BAR = 3
SIG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02


def est_slots(out_dir):
    """输出 MIDI → [(格号, 音频时间, 同格细类集合)]（格 = 16 分音符，MIDI 内格号即网格格号）。"""
    ana = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    mf = mido.MidiFile(str(out_dir / "drums.mid"))
    groups, sec, tick, tempo = {}, 0.0, 0, 500000
    for msg in mido.merge_tracks(mf.tracks):
        tick += msg.time
        sec += mido.tick2second(msg.time, mf.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        if msg.type == "note_on" and msg.velocity > 0 and msg.note in GM_TO_SUB:
            slot = round(tick * 4 / mf.ticks_per_beat)
            groups.setdefault(slot, [slot, ana["bar_start"] + sec, set()])[2].add(GM_TO_SUB[msg.note])
    return [tuple(v) for _, v in sorted(groups.items())]


def power(x, a, b):
    s = x[max(int(a * SR), 0):max(int(b * SR), 0)]
    return float(np.mean(s ** 2)) if len(s) else 0.0


def margin(mono, t, mode, downbeat=False):
    """log(ride/crash)（振幅尺度，与现行 STRONG_CRASH 同单位）：>0 偏 ride。"""
    if mode == "tot":
        r, c = power(mono["ride"], t - 0.02, t + 0.06), power(mono["crash"], t - 0.02, t + 0.06)
        return 0.5 * np.log((r + 1e-18) / (c + 1e-18))
    if mode == "incAC":
        # A + C：C = 新增几乎全在 crash 轨（≥95%）且新增量 ≥ K × ride+crash 总量 → 视为明显 crash
        #（下限按总量算，前一记 crash 余音大时比值被压小：test3 125.5 比值仅 −1.47）
        post = {k: power(mono[k], t - 0.02, t + 0.05) for k in ("hh", "ride", "crash")}
        pre = {k: power(mono[k], t - 0.07, t - 0.025) for k in ("hh", "ride", "crash")}
        inc = {k: max(post[k] - pre[k], 0.0) for k in post}
        rc = inc["ride"] + inc["crash"]
        if downbeat and rc < 0.5 * sum(inc.values()):
            return margin(mono, t, "tot")
        if inc["crash"] >= 0.95 * rc and inc["crash"] >= SIG * (post["ride"] + post["crash"]) and rc > 0:
            return -1.96
        return margin(mono, t, "inc")
    if mode in ("incA", "incB"):
        # 拆开检验：A 只加"新增主要在踩镲轨且在小节第一拍 → 总能量"；B 只把下限改为按新增量计算（新增可忽略 → 0）
        post = {k: power(mono[k], t - 0.02, t + 0.05) for k in ("hh", "ride", "crash")}
        pre = {k: power(mono[k], t - 0.07, t - 0.025) for k in ("hh", "ride", "crash")}
        inc = {k: max(post[k] - pre[k], 0.0) for k in post}
        rc = inc["ride"] + inc["crash"]
        if mode == "incA":
            if downbeat and rc < 0.5 * sum(inc.values()):
                return margin(mono, t, "tot")
            return margin(mono, t, "inc")
        if rc < SIG * (post["ride"] + post["crash"]):
            return 0.0
        eps = 0.02 * rc
        return 0.5 * np.log((inc["ride"] + eps) / (inc["crash"] + eps))
    if mode == "inc2":
        # 第二版（用户指出 test3 124.1、125.5）：新增主要在踩镲轨 → 改用总能量（DrumSep 常把 crash 分进踩镲轨）；
        # 下限按新增量本身算（按总量算时，前一记 crash 的余音会把比值压小）；新增整体可忽略 → 0
        post = {k: power(mono[k], t - 0.02, t + 0.05) for k in ("hh", "ride", "crash")}
        pre = {k: power(mono[k], t - 0.07, t - 0.025) for k in ("hh", "ride", "crash")}
        inc = {k: max(post[k] - pre[k], 0.0) for k in post}
        total_inc = sum(inc.values())
        if total_inc < SIG * sum(post.values()):
            return 0.0
        rc = inc["ride"] + inc["crash"]
        if rc < 0.5 * total_inc:
            return margin(mono, t, "tot")
        eps = 0.02 * rc
        return 0.5 * np.log((inc["ride"] + eps) / (inc["crash"] + eps))
    post = {k: power(mono[k], t - 0.02, t + 0.05) for k in ("ride", "crash")}
    pre = {k: power(mono[k], t - 0.07, t - 0.025) for k in ("ride", "crash")}
    inc = {k: max(post[k] - pre[k], 0.0) for k in post}
    eps = 0.02 * (post["ride"] + post["crash"]) + 1e-18     # 新增量相对总量可忽略时 → 接近 0，交给上下文
    return 0.5 * np.log((inc["ride"] + eps) / (inc["crash"] + eps))


def label(cy, m, spb, rule, accent, strong=1.0):
    slots = np.array([s for s, _ in cy])
    out = []
    for (s, _), mm in zip(cy, m):
        dense = np.sum(np.abs(slots - s) <= spb) / 3 >= DENSE_PER_BAR
        downbeat = s % spb == 0
        sc = mm < -strong
        sub = "RIDE" if mm > 0 else "CRASH"
        if dense:
            sub = "CRASH" if (sc and downbeat) or (rule == "acc" and mm < -accent) else "RIDE"
        elif downbeat or sc:
            sub = "CRASH"
        out.append(sub)
    return out


def truth_at(ref, t, tol=0.05):
    near = [(abs(rt - t), s) for rt, s in ref if abs(rt - t) <= tol and FAMILY_OF[s] in ("HH", "CY")]
    if not near:
        return None
    s = min(near)[1]
    return "HH" if FAMILY_OF[s] == "HH" else ("RIDE" if s in ("CY_ride", "CY_bell") else "CRASH")


# （指标, 规则, 加花门槛）：加花门槛只用于密集段落中非小节第一拍的音符；稀疏段与小节第一拍沿用 STRONG_CRASH = 1.0
# 注意 inc 的比值因 eps 上限约 ±1.96
VARIANTS = [("inc", "acc", 1.6), ("incA", "acc", 1.6), ("incAC", "acc", 1.6)]


def song(out_dir, ref):
    ana = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    spb = 16 if ana["meter"] == "4/4" else 12
    mono = {k: v.astype(np.float32).mean(0) for k, v in zip(STEMS, np.load(out_dir / "drumsep.npy"))}
    cy = [(slot, t) for slot, t, subs in est_slots(out_dir) if any(FAMILY_OF[x] == "CY" for x in subs)]
    slots = [(slot, None) for slot, _ in cy]
    cy = [(t, None) for _, t in cy]
    res = {}
    for mode, rule, accent in VARIANTS:
        m = [margin(mono, t, mode, s % spb == 0) for (t, _), (s, _) in zip(cy, slots)]
        pred = label(slots, m, spb, rule, accent)
        res[(mode, rule, accent)] = Counter((truth_at(ref, t), p) for (t, _), p in zip(cy, pred))
    return res


def summarize(name, res):
    print(f"\n{name}")
    for key, conf in res.items():
        ok = conf[("RIDE", "RIDE")] + conf[("CRASH", "CRASH")]
        n = sum(v for (t, _), v in conf.items() if t in ("RIDE", "CRASH"))
        print(f"  {key[0]}/{key[1]}/{key[2]}：ride/crash 正确 {ok}/{n} = {ok / max(n, 1):.1%}  "
              f"ride→crash {conf[('RIDE', 'CRASH')]:>3}  crash→ride {conf[('CRASH', 'RIDE')]:>3}")


def main():
    total = {}
    def add(res):
        for k, c in res.items():
            total.setdefault(k, Counter()).update(c)

    ref_t = gm_events_to_subs(midi_events(ROOT / "output/test/m2/reference.mid", -0.505))
    r = song(ROOT / "output/regress/test", ref_t)
    summarize("test", r)
    synth = Counter()
    a_tot = {}
    for case in sorted((ROOT / "data" / "synth").iterdir()):
        out_dir = ROOT / "output" / "suite" / "A" / case.name
        if not (out_dir / "drumsep.npy").exists():
            continue
        ref = gm_events_to_subs(midi_events(case / "performance.mid"))
        for k, c in song(out_dir, ref).items():
            a_tot.setdefault(k, Counter()).update(c)
    summarize("合成 A（12 首合计）", a_tot)
    b_tot = {}
    for wav in sorted((MDB / "audio" / "full_mix").glob("*_MIX.wav")):
        name = wav.stem.replace("_MIX", "")
        out_dir = ROOT / "output" / "suite" / "B" / wav.stem
        if not (out_dir / "drumsep.npy").exists():
            continue
        ref = []
        for line in (MDB / "annotations" / "subclass" / f"{name}_subclass.txt").read_text().split("\n"):
            p = line.split()
            if len(p) == 2 and p[1] in MDB_SUB:
                ref.append((float(p[0]), MDB_SUB[p[1]]))
        for k, c in song(out_dir, ref).items():
            b_tot.setdefault(k, Counter()).update(c)
    summarize("MDB（23 首合计）", b_tot)


if __name__ == "__main__":
    main()
