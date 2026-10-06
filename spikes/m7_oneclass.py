"""M7 试验（spike）：踩镲 / 吊镲类边界——歌内单类判别 + crash 角色保护（方案 C + B），在 test2、test、MDB 上验证。

用法：python spikes/m7_oneclass.py
做法（每首歌独立）：
  1 踩镲种子：当前输出为踩镲，且 DrumSep 踩镲轨占镲片三轨能量 ≥ 80%
  2 用种子的音色特征（m7_cluster.features）拟合 Ledoit-Wolf 协方差，得"本曲踩镲音色范围"；
    边界 = 种子自身马氏距离（五折交叉）的 95% 分位
  3 当前标为吊镲类、距离在边界内、且不是 crash 角色（小节第一拍并与底鼓同格）的音符 → 改回踩镲
评估三类（HH / RIDE / CRASH）：每个输出的镲片类音符，与参考在 ±50ms 内最近的镲片类标注比对。
演进见 spikes/m7_selftrain.py 与 log.md：无监督聚类纯度不够；双类自学习因 ride/crash 种子太少不可用；
crash 角色保护不看 crash 轨占比（test2 中 DrumSep 把多数真 crash 分到了踩镲轨）。
"""
import json
import sys
from collections import Counter
from pathlib import Path

import mido
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "spikes"))
sys.path.insert(0, str(ROOT / "tests"))
from m7_cluster import EDGES, FREQS, N_FFT, SR, features  # noqa: E402

FEAT = sys.argv[1] if len(sys.argv) > 1 else "tot"     # tot = 总能量特征；inc = 只看击点新增部分


def features_inc(cym, stems, t, t_next):
    """新增部分的音色特征：击点后频谱减击点前频谱（负值截为 0）、新增能量的余音比、三轨新增能量占比。
    前一记 crash 的余音会主导总能量特征（test3 第 84~100 小节每小节第 4 拍 crash，其后踩镲全被算到踩镲范围之外）。"""
    i = int((t + 0.005) * SR)
    j = i - N_FFT - int(0.01 * SR)
    if j < 0 or i + N_FFT > len(cym):
        return None
    win = np.hanning(N_FFT)
    post = np.abs(np.fft.rfft(cym[i:i + N_FFT] * win)) ** 2
    pre = np.abs(np.fft.rfft(cym[j:j + N_FFT] * win)) ** 2
    p = np.maximum(post - pre, 0)
    bands = np.log([p[(FREQS >= a) & (FREQS < b)].sum() + 1e-12 for a, b in zip(EDGES[:-1], EDGES[1:])])

    def pw(x, a, b):
        s = x[max(int(a * SR), 0):max(int(b * SR), 0)]
        return float(np.mean(s ** 2)) if len(s) else 0.0
    base = pw(cym, t - 0.07, t - 0.025)
    att = max(pw(cym, t - 0.005, t + 0.04) - base, 0) + 1e-12
    end = min(t + 0.19, t_next - 0.01)
    decay = (max(pw(cym, t + 0.04, end) - base, 0) / att) ** 0.5 if end - (t + 0.04) >= 0.03 else 0.5
    e = {k: max(pw(stems[k], t - 0.02, t + 0.05) - pw(stems[k], t - 0.07, t - 0.025), 0) for k in ("hh", "ride", "crash")}
    tot = sum(e.values()) + 1e-12
    return np.concatenate([bands - bands.mean(), [np.log(decay + 1e-3), e["hh"] / tot, e["ride"] / tot, e["crash"] / tot]])
from drumscribe.drumsep import STEMS  # noqa: E402
from drumscribe.evaluate import gm_events_to_subs  # noqa: E402
from drumscribe.kit import FAMILY_OF, GM_TO_SUB  # noqa: E402
from run_suite import MDB, MDB_SUB, midi_events  # noqa: E402

SEED_HH_SHARE = 0.8
LABEL = lambda sub: "HH" if FAMILY_OF[sub] == "HH" else ("RIDE" if sub in ("CY_ride", "CY_bell") else "CRASH")


def est_notes(out_dir):
    """输出 MIDI → [(音频时间, 所在格是否小节第一拍, 同格细类集合)]。"""
    ana = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    mf = mido.MidiFile(str(out_dir / "drums.mid"))
    spb = 16 if ana["meter"] == "4/4" else 12
    groups, sec, tick = {}, 0.0, 0
    tempo = 500000
    for msg in mido.merge_tracks(mf.tracks):
        tick += msg.time
        sec += mido.tick2second(msg.time, mf.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        if msg.type == "note_on" and msg.velocity > 0 and msg.note in GM_TO_SUB:
            slot = round(tick * 4 / mf.ticks_per_beat)
            g = groups.setdefault(slot, [ana["bar_start"] + sec, slot % spb == 0, set()])
            g[2].add(GM_TO_SUB[msg.note])
    return [tuple(v) for _, v in sorted(groups.items())]


def truth_at(ref, t, tol=0.05):
    near = [(abs(rt - t), s) for rt, s in ref if abs(rt - t) <= tol and FAMILY_OF[s] in ("HH", "CY")]
    return LABEL(min(near)[1]) if near else None


def process(out_dir, ref):
    stems = {k: v.astype(np.float32).mean(0) for k, v in zip(STEMS, np.load(out_dir / "drumsep.npy"))}
    cym = stems["hh"] + stems["ride"] + stems["crash"]
    notes = [n for n in est_notes(out_dir) if any(FAMILY_OF[s] in ("HH", "CY") for s in n[2])]
    rows = []
    for k, (t, downbeat, subs) in enumerate(notes):
        t_next = notes[k + 1][0] if k + 1 < len(notes) else t + 1
        f = (features_inc if FEAT == "inc" else features)(cym, stems, t, t_next)
        if f is None:
            continue
        cur = LABEL(sorted(s for s in subs if FAMILY_OF[s] in ("HH", "CY"))[0])
        rows.append({"f": f, "cur": cur, "seed": cur == "HH" and f[-3] >= SEED_HH_SHARE,
                     "crash_role": downbeat and "BD" in subs, "truth": truth_at(ref, t)})
    if not rows:
        return rows, 0
    X = StandardScaler().fit_transform(np.array([r["f"] for r in rows]))
    seeds = np.array([i for i, r in enumerate(rows) if r["seed"]])
    changed = 0
    for r in rows:
        r["new"] = r["cur"]
    if len(seeds) >= 30:
        cv_d = np.empty(len(seeds))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(seeds):
            cv_d[te] = LedoitWolf().fit(X[seeds[tr]]).mahalanobis(X[seeds[te]])
        d = LedoitWolf().fit(X[seeds]).mahalanobis(X)
        thr = np.percentile(cv_d, 95)
        for i, r in enumerate(rows):
            if r["cur"] in ("RIDE", "CRASH") and d[i] <= thr and not r["crash_role"]:
                r["new"] = "HH"
                changed += 1
    return rows, changed


def report(name, rows, changed, verbose=True):
    lines = []
    for key in ("cur", "new"):
        ok = [r[key] == r["truth"] for r in rows if r["truth"]]
        conf = Counter((r["truth"], r[key]) for r in rows if r["truth"])
        lines.append((key, sum(ok), len(ok), conf))
    if verbose:
        print(f"\n{name}：镲片类音符 {len(rows)}，改回踩镲 {changed}")
        for key, ok, n, conf in lines:
            print(f"  {'当前' if key == 'cur' else '改后'}：{ok}/{n} = {ok / max(n, 1):.0%}；" + "；".join(
                f"{t}→" + "/".join(f"{p} {c}" for (tt, p), c in sorted(conf.items()) if tt == t)
                for t in ("HH", "RIDE", "CRASH") if any(tt == t for tt, _ in conf)))
    return lines


def main():
    # test2、test：参考 MIDI 换算到音频时间（test2 与输出同格、test 参考谱时间 − 0.505 秒，见 log.md）
    t2_ana = json.loads((ROOT / "output/test2re4/analysis.json").read_text(encoding="utf-8"))
    ref_t2 = gm_events_to_subs(midi_events(ROOT / "tests/references/test2_reference.mid", t2_ana["bar_start"]))
    # test2 参考 MIDI 为 193 BPM，输出为 192.99，差异可忽略
    report("test2re4", *process(ROOT / "output/test2re4", ref_t2))
    ref_t = gm_events_to_subs(midi_events(ROOT / "output/test/m2/reference.mid", -0.505))
    report("test", *process(ROOT / "output/regress/test", ref_t))

    total = {"cur": Counter(), "new": Counter()}
    print("\nMDB（逐曲：当前 → 改后 三类正确率；改回踩镲数）")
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
        rows, changed = process(out_dir, ref)
        lines = report(name, rows, changed, verbose=False)
        for key, ok, n, conf in lines:
            total[key]["ok"] += ok
            total[key]["n"] += n
            total[key].update({f"{a}>{b}": c for (a, b), c in conf.items()})
        (_, ok0, n0, _), (_, ok1, n1, _) = lines
        if n0:
            mark = "  ← 变化" if ok0 != ok1 else ""
            print(f"  {name.replace('MusicDelta_', ''):<14} {ok0 / n0:4.0%} → {ok1 / n1:4.0%}  改 {changed:>3}{mark}")
    for key in ("cur", "new"):
        c = total[key]
        print(f"  MDB 合计{'当前' if key == 'cur' else '改后'}：{c['ok']}/{c['n']} = {c['ok'] / c['n']:.1%}；" +
              "  ".join(f"{k} {v}" for k, v in sorted(c.items()) if ">" in k and k.split(">")[0] != k.split(">")[1]))


if __name__ == "__main__":
    main()
