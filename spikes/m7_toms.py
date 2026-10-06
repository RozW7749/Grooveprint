"""M7 试验（spike）：嗵鼓高 / 中 / 落地——DrumSep 嗵鼓轨音高 + 歌内按相对音高分组。

用法：python spikes/m7_toms.py
背景：嗵鼓细类目前一律记为中嗵（正确率 18~20%）。m7_drumsep.py 发现合成集主频分得开，真实录音各套鼓调音不同，
应按曲内相对音高分组。
音高：输出音符格点时间起、到下一次嗵鼓击打前（最长 150ms）的嗵鼓轨频谱，50~400Hz 内的峰值频率。
分组：曲内音高（半音刻度）做一维聚类，组数按"相邻组中心至少差 MIN_GAP 半音、每组至少 MIN_SHARE 的音符"选 1~3；
      3 组 → 高 / 中 / 落地；2 组 → 高 / 落地；1 组 → 中。
评估：每个输出的嗵鼓音符与参考 ±50ms 内最近的嗵鼓标注比对细类。
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "spikes"))
from m7_hhopen import est_slots  # noqa: E402
from drumscribe.drumsep import STEMS  # noqa: E402
from drumscribe.evaluate import gm_events_to_subs  # noqa: E402
from drumscribe.kit import FAMILY_OF  # noqa: E402
from run_suite import MDB, MDB_SUB, midi_events  # noqa: E402

SR = 44100
N_FFT = 8192
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
BAND = (FREQS > 50) & (FREQS < 400)
MIN_GAP = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
MIN_SHARE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
PEAK = sys.argv[3] if len(sys.argv) > 3 else "low"
FLOOR_HZ = float(sys.argv[4]) if len(sys.argv) > 4 else 97.0
GROUP = sys.argv[5] if len(sys.argv) > 5 else "dp"


def pitch(toms, t, t_next):
    end = min(t + 0.15, t_next - 0.005)
    seg = toms[max(int((t - 0.005) * SR), 0):int(end * SR)]
    if len(seg) < 512:
        return None
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), N_FFT))[BAND]
    f = FREQS[BAND]
    if PEAK == "max":
        return float(f[np.argmax(spec)])
    # 最低的显著峰（≥ 最高峰的 30%）：最高峰有时是鼓皮第二振动模式（约基频 1.6 倍）
    peaks = np.where((spec[1:-1] >= spec[:-2]) & (spec[1:-1] >= spec[2:]) & (spec[1:-1] >= 0.3 * spec.max()))[0] + 1
    return float(f[peaks[0]]) if len(peaks) else float(f[np.argmax(spec)])


def group(semis):
    """一维聚类：k = 3, 2, 1 依次尝试，取第一个满足间隔与占比条件的。返回每个音符的组号（0 = 最高）。"""
    x = np.array(semis)
    for k in (3, 2):
        if len(x) < 2 * k:
            continue
        centers = np.percentile(x, np.linspace(10, 90, k))
        for _ in range(30):
            lab = np.argmin(np.abs(x[:, None] - centers[None]), axis=1)
            new = np.array([np.median(x[lab == j]) if np.any(lab == j) else centers[j] for j in range(k)])
            if np.allclose(new, centers):
                break
            centers = new
        order = np.argsort(-centers)
        c = centers[order]
        share = np.array([np.mean(lab == j) for j in order])
        if np.all(np.diff(-c) >= MIN_GAP) and np.all(share >= MIN_SHARE):
            rank = {j: r for r, j in enumerate(order)}
            return [rank[j] for j in lab], k
    return [0] * len(x), 1


NAMES = {3: ("TT_high", "TT_mid", "TT_floor"), 2: ("TT_high", "TT_floor"), 1: ("TT_mid",)}


def song(out_dir, ref):
    toms = np.load(out_dir / "drumsep.npy")[STEMS.index("toms")].astype(np.float32)
    toms = 0.5 * (toms[0] + toms[1])
    notes, spb = est_slots(out_dir)
    tt = [(s, t) for s, t, subs in notes if any(FAMILY_OF[x] == "TT" for x in subs)]
    rows = []
    for k, (s, t) in enumerate(tt):
        p = pitch(toms, t, tt[k + 1][1] if k + 1 < len(tt) else t + 1)
        if p is None:
            continue
        near = [(abs(rt - t), x) for rt, x in ref if abs(rt - t) <= 0.05 and FAMILY_OF[x] == "TT"]
        rows.append({"t": t, "f": p, "truth": min(near)[1] if near else None})
    if not rows:
        return rows, 0
    semis = [12 * np.log2(r["f"] / 100) for r in rows]
    if GROUP == "dp":       # 正式代码中的一维最优分割（drumscribe/subdivide.py）
        from drumscribe.subdivide import _tom_groups
        lab, centers = _tom_groups(semis)
        k = len(centers)
    else:
        lab, k = group(semis)
        centers = [np.median([x for x, g in zip(semis, lab) if g == j]) for j in range(k)]
    floor = lambda j: 100 * 2 ** (centers[j] / 12) < FLOOR_HZ
    if k == 3:
        names = NAMES[3]
    elif k == 2:          # 高组：低组是落地嗵时记中嗵，否则记高嗵
        names = ("TT_mid", "TT_floor") if floor(1) else ("TT_high", "TT_mid")
    else:
        names = ("TT_floor",) if floor(0) else ("TT_mid",)
    for r, g in zip(rows, lab):
        r["pred"] = names[g]
    return rows, k


def show(name, rows, k, verbose=True):
    truth = [r for r in rows if r["truth"]]
    ok = sum(r["pred"] == r["truth"] for r in truth)
    if verbose:
        by = {}
        for r in truth:
            by.setdefault(r["truth"], []).append(r["f"])
        desc = "  ".join(f"{c} {len(v)} 个 中位 {np.median(v):.0f}Hz（{np.percentile(v, 25):.0f}~{np.percentile(v, 75):.0f}）"
                         for c, v in sorted(by.items()))
        conf = Counter((r["truth"], r["pred"]) for r in truth)
        print(f"{name}：分 {k} 组；正确 {ok}/{len(truth)}；{desc}")
        print("    " + "  ".join(f"{a}>{b} {v}" for (a, b), v in sorted(conf.items()) if a != b))
    return ok, len(truth)


def main():
    tot = Counter()
    for case in sorted((ROOT / "data" / "synth").iterdir()):
        d = ROOT / "output" / "suite" / "A" / case.name
        rows, k = song(d, gm_events_to_subs(midi_events(case / "performance.mid")))
        ok, n = show(f"A {case.name}", rows, k, verbose=bool(rows))
        tot["A_ok"] += ok
        tot["A_n"] += n
    for wav in sorted((MDB / "audio" / "full_mix").glob("*_MIX.wav")):
        name = wav.stem.replace("_MIX", "")
        ref = []
        for line in (MDB / "annotations" / "subclass" / f"{name}_subclass.txt").read_text().split("\n"):
            p = line.split()
            if len(p) == 2 and p[1] in MDB_SUB:
                ref.append((float(p[0]), MDB_SUB[p[1]]))
        rows, k = song(ROOT / "output" / "suite" / "B" / wav.stem, ref)
        ok, n = show(f"MDB {name}", rows, k, verbose=any(r["truth"] for r in rows))
        tot["B_ok"] += ok
        tot["B_n"] += n
    ana = json.loads((ROOT / "output/test2re12/analysis.json").read_text(encoding="utf-8"))
    rows, k = song(ROOT / "output/test2re12",
                   gm_events_to_subs(midi_events(ROOT / "tests/references/test2_reference.mid", ana["bar_start"])))
    show("test2", rows, k)
    rows, k = song(ROOT / "output/regress_m8/test",
                   gm_events_to_subs(midi_events(ROOT / "output/test/m2/reference.mid", -0.505)))
    show("test", rows, k)
    print(f"\n合计：合成 {tot['A_ok']}/{tot['A_n']}，MDB {tot['B_ok']}/{tot['B_n']}")


if __name__ == "__main__":
    main()
