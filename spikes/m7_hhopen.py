"""M7 试验（spike）：踩镲开 / 闭——余音比 + 起音音量门槛 + 小节内一致。

用法：python spikes/m7_hhopen.py
背景：m7_hh_rules.py 的阈值规则 test 上误报多（标为开镲的仅约 34% 是真开镲），暂未启用。用户精听 test3re4：
第 61 小节第 1 拍、67 小节第 5 拍、71 小节第 6 拍是开镲；第 84~100 小节踩镲全是开镲，只标出了极个别。
观察（test3）：起音足够响的踩镲，开镲余音比 0.9~2.0，闭镲 0.15~0.54；起音很弱的（多为其他镲片串入踩镲轨）余音比不可靠。
特征（DrumSep 踩镲轨，输出音符的格点时间处）：
  余音比 dec：起音后 30ms 到下一次镲片类击打之前（最长 180ms）的均方根 / 起音 35ms 均方根
  相对音量 rel：起音均方根 / 本曲踩镲起音均方根中位数
规则：rel ≥ R_MIN 且 dec ≥ TAU → 开镲；可选小节内一致：一小节内可靠音符（rel ≥ R_MIN）中开镲占比 ≥ 2/3 且 ≥ 2 个
      → 该小节踩镲全记开镲；占比 ≤ 1/3 时保留单个判定（重音开镲）。
评估：每个输出的踩镲音符，与参考 ±50ms 内最近的踩镲标注比对（闭 / 开 / 脚踩；脚踩按"应记闭镲"计）。
"""
import json
import sys
from collections import Counter
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from drumscribe.drumsep import STEMS  # noqa: E402
from drumscribe.evaluate import gm_events_to_subs  # noqa: E402
from drumscribe.kit import FAMILY_OF, GM_TO_SUB  # noqa: E402
from run_suite import MDB, MDB_SUB, midi_events  # noqa: E402

SR = 44100
DEC = sys.argv[1] if len(sys.argv) > 1 else "tot"      # tot = 原余音比；inc = 扣除击点前底噪


def est_slots(out_dir):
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
    spb = 16 if ana["meter"] == "4/4" else 12
    return [tuple(v) for _, v in sorted(groups.items())], spb


def rms(x, a, b):
    s = x[max(int(a * SR), 0):max(int(b * SR), 0)]
    return float(np.sqrt(np.mean(s ** 2))) if len(s) else 0.0


def song_feats(out_dir):
    hh = np.load(out_dir / "drumsep.npy")[STEMS.index("hh")].astype(np.float32).mean(0)
    notes, spb = est_slots(out_dir)
    cym = [(s, t, subs) for s, t, subs in notes if any(FAMILY_OF[x] in ("HH", "CY") for x in subs)]
    rows = []
    for k, (s, t, subs) in enumerate(cym):
        if not any(FAMILY_OF[x] == "HH" for x in subs):
            continue
        t_next = cym[k + 1][1] if k + 1 < len(cym) else t + 1
        att = rms(hh, t - 0.005, t + 0.03) + 1e-9
        end = min(t + 0.18, t_next - 0.01)
        if end - (t + 0.03) < 0.03:
            dec = np.nan
        elif DEC == "inc":      # 扣除击点前的底噪（其他镲片余音串入踩镲轨）
            pre = rms(hh, t - 0.06, t - 0.015) ** 2
            dec = (max(rms(hh, t + 0.03, end) ** 2 - pre, 0) / max(att ** 2 - pre, 1e-18)) ** 0.5
        else:
            dec = rms(hh, t + 0.03, end) / att
        rows.append({"slot": s, "t": t, "dec": dec, "att": att})
    med = np.median([r["att"] for r in rows]) if rows else 1
    for r in rows:
        r["rel"] = r["att"] / med
    return rows, spb


def predict(rows, spb, tau, r_min, smooth):
    reliable = lambda r: r["rel"] >= r_min and not np.isnan(r["dec"])
    pred = {id(r): reliable(r) and r["dec"] >= tau for r in rows}
    if smooth:
        bars = {}
        for r in rows:
            bars.setdefault(r["slot"] // spb, []).append(r)
        for rs in bars.values():
            rel = [r for r in rs if reliable(r)]
            n_open = sum(pred[id(r)] for r in rel)
            if len(rel) >= 2 and n_open >= 2 and 3 * n_open >= 2 * len(rel):
                for r in rs:
                    pred[id(r)] = True
    return pred


def predict_section(rows, spb, tau, r_min, tau_acc, r_acc):
    """段落 + 重音：相邻两小节（本小节与前或后一小节）可靠音符中开镲 ≥ 2/3 且 ≥ 3 个 → 本小节踩镲全记开镲；
    其余只有余音 ≥ tau_acc 且相对音量 ≥ r_acc 的单个音记开镲。"""
    reliable = lambda r: r["rel"] >= r_min and not np.isnan(r["dec"])
    bars = {}
    for r in rows:
        bars.setdefault(r["slot"] // spb, []).append(r)
    stat = {b: (sum(r["dec"] >= tau for r in rs if reliable(r)), sum(reliable(r) for r in rs)) for b, rs in bars.items()}
    pred = {}
    for b, rs in bars.items():
        section = False
        for nb in (b - 1, b + 1):
            o = stat[b][0] + stat.get(nb, (0, 0))[0]
            n = stat[b][1] + stat.get(nb, (0, 0))[1]
            if o >= 3 and 3 * o >= 2 * n:
                section = True
        for r in rs:
            pred[id(r)] = section or (not np.isnan(r["dec"]) and r["dec"] >= tau_acc and r["rel"] >= r_acc)
    return pred


def truth_hh(ref, t, tol=0.05):
    near = [(abs(rt - t), s) for rt, s in ref if abs(rt - t) <= tol and FAMILY_OF[s] == "HH"]
    return min(near)[1] if near else None


GRID = [(tau, r_min, tau_acc, r_acc) for tau in (0.6, 0.8) for r_min in (0.5, 0.8)
        for tau_acc in (0.9, 1.2) for r_acc in (1.5, 2.0, 9.0)]


def evaluate(data):
    """data: [(rows, spb, ref)] → {参数: Counter((真值, 是否判开))}。"""
    res = {}
    for key in GRID:
        c = Counter()
        for rows, spb, ref in data:
            pred = predict_section(rows, spb, *key)
            for r in rows:
                tr = truth_hh(ref, r["t"])
                if tr:
                    c[(tr, pred[id(r)])] += 1
        res[key] = c
    return res


def show(name, res):
    print(f"\n{name}（真开镲 / 真闭镲+脚踩 数量；判开镲：召回、精确；闭镲保留率；踩镲细分正确率）")
    for key, c in res.items():
        op = c[("HH_open", True)] + c[("HH_open", False)]
        cl = sum(v for (t, _), v in c.items() if t != "HH_open")
        tp, fp = c[("HH_open", True)], sum(v for (t, p), v in c.items() if t != "HH_open" and p)
        acc = (tp + cl - fp) / max(op + cl, 1)
        base = cl / max(op + cl, 1)
        print(f"  段落 τ={key[0]:.1f} 音量≥{key[1]:.1f} 重音 余音≥{key[2]:.1f} 音量≥{key[3]:.1f}：开 {op} 闭 {cl}  召回 {tp / max(op, 1):4.0%} "
              f"精确 {tp / max(tp + fp, 1):4.0%}  闭镲保留 {1 - fp / max(cl, 1):4.0%}  正确率 {base:4.0%} → {acc:4.0%}")


def main():
    t2 = json.loads((ROOT / "output/test2re7/analysis.json").read_text(encoding="utf-8"))
    rows, spb = song_feats(ROOT / "output/test2re7")
    show("test2", evaluate([(rows, spb, gm_events_to_subs(midi_events(ROOT / "tests/references/test2_reference.mid",
                                                                        t2["bar_start"])))]))
    rows, spb = song_feats(ROOT / "output/regress/test")
    show("test", evaluate([(rows, spb, gm_events_to_subs(midi_events(ROOT / "output/test/m2/reference.mid", -0.505)))]))
    data = []
    for wav in sorted((MDB / "audio" / "full_mix").glob("*_MIX.wav")):
        name = wav.stem.replace("_MIX", "")
        out_dir = ROOT / "output" / "suite" / "B" / wav.stem
        ref = []
        for line in (MDB / "annotations" / "subclass" / f"{name}_subclass.txt").read_text().split("\n"):
            p = line.split()
            if len(p) == 2 and p[1] in MDB_SUB:
                ref.append((float(p[0]), MDB_SUB[p[1]]))
        rows, spb = song_feats(out_dir)
        if rows:
            data.append((rows, spb, ref))
    show("MDB（23 首合计）", evaluate(data))


if __name__ == "__main__":
    main()
