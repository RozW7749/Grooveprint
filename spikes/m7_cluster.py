"""M7 试验（spike）：方案 C——歌内按音色给镲片类击打聚类，看每组是否对应一片真实的镲。

用法：python spikes/m7_cluster.py
对每首歌：取最终输出中所有踩镲 / 吊镲类音符（不论当前标签），在 DrumSep 三条镲片轨之和（hh+ride+crash，
避开同时响起的军鼓、底鼓）上提取音色特征，k=2~4 聚类（轮廓系数选 k），再用参考答案看每组的真实细类构成。
  test2：B 站动态鼓谱人工读谱（tests/references/test2_reference.mid），开镲为主
  test ：用户人工抄录谱（output/test/m2/reference.mid），ride 为主
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import mido
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drumscribe.drumsep import STEMS  # noqa: E402
from drumscribe.evaluate import best_offset, load_slots  # noqa: E402
from drumscribe.kit import FAMILY_OF, GM_TO_SUB  # noqa: E402

SR = 44100
N_FFT = 2048
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
EDGES = np.geomspace(2000, 16000, 13)          # 2~16kHz 分 12 个对数频带


def gm_slots(path):
    mf = mido.MidiFile(str(path))
    out = defaultdict(set)
    for tr in mf.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and msg.note in GM_TO_SUB:
                out[round(t * 4 / mf.ticks_per_beat)].add(GM_TO_SUB[msg.note])
    return out


def features(cym, stems, t, t_next):
    """音色特征：高频频谱形状（12 带对数能量，减去均值只留形状）、余音比、三轨能量占比。"""
    i = int((t + 0.005) * SR)
    seg = cym[i:i + N_FFT]
    if len(seg) < N_FFT:
        return None
    p = np.abs(np.fft.rfft(seg * np.hanning(N_FFT))) ** 2
    bands = np.log([p[(FREQS >= a) & (FREQS < b)].sum() + 1e-12 for a, b in zip(EDGES[:-1], EDGES[1:])])
    shape = bands - bands.mean()

    def rms(x, a, b):
        s = x[max(int(a * SR), 0):max(int(b * SR), 0)]
        return float(np.sqrt(np.mean(s ** 2))) if len(s) else 0.0
    att = rms(cym, t - 0.005, t + 0.04) + 1e-9
    end = min(t + 0.04 + 0.15, t_next - 0.01)
    decay = rms(cym, t + 0.04, end) / att if end - (t + 0.04) >= 0.03 else 0.5
    e = {k: rms(stems[k], t - 0.005, t + 0.06) for k in ("hh", "ride", "crash")}
    tot = sum(e.values()) + 1e-9
    return np.concatenate([shape, [np.log(decay + 1e-3), e["hh"] / tot, e["ride"] / tot, e["crash"] / tot]])


def analyze(name, out_dir, ref_mid):
    ana = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    step = 60 / ana["bpm"] / 4
    stems = {k: v.astype(np.float32).mean(0) for k, v in zip(STEMS, np.load(out_dir / "drumsep.npy"))}
    cym = stems["hh"] + stems["ride"] + stems["crash"]

    est = gm_slots(out_dir / "drums.mid")
    ref = gm_slots(ref_mid)
    fam = lambda d: {s: {FAMILY_OF[x] for x in v} for s, v in d.items()}
    off = best_offset(fam(ref), fam(est))
    slots = sorted(s for s, v in est.items() if any(FAMILY_OF[x] in ("HH", "CY") for x in v))
    X, truth, current = [], [], []
    for k, s in enumerate(slots):
        t = ana["bar_start"] + s * step
        t_next = ana["bar_start"] + slots[k + 1] * step if k + 1 < len(slots) else t + 1
        f = features(cym, stems, t, t_next)
        if f is None:
            continue
        X.append(f)
        r = [x for x in ref.get(s + off, ()) if FAMILY_OF[x] in ("HH", "CY")]
        truth.append(r[0] if len(r) == 1 else ("+".join(sorted(r)) if r else "（参考无镲片）"))
        current.append("+".join(sorted(x for x in est[s] if FAMILY_OF[x] in ("HH", "CY"))))
    X = StandardScaler().fit_transform(np.array(X))

    scores = {}
    for k in (2, 3, 4):
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        scores[k] = (silhouette_score(X, lab), lab)
    k = max(scores, key=lambda q: scores[q][0])
    print(f"\n===== {name}：{len(X)} 个镲片类音符；轮廓系数 " +
          "  ".join(f"k={q}:{scores[q][0]:.2f}" for q in scores) + f" → 取 k={k}")
    for kk in sorted({2, 3, k}):
        lab = scores[kk][1]
        print(f"  [k={kk}]")
        for c in range(kk):
            idx = np.where(lab == c)[0]
            t_cnt = Counter(truth[i] for i in idx).most_common(4)
            c_cnt = Counter(current[i] for i in idx).most_common(3)
            print(f"    组{c}（{len(idx):>3}）真实：" + "，".join(f"{a} {b}" for a, b in t_cnt)
                  + "   当前输出：" + "，".join(f"{a} {b}" for a, b in c_cnt))


def main():
    analyze("test2re4", ROOT / "output" / "test2re4", ROOT / "tests" / "references" / "test2_reference.mid")
    analyze("test（regress）", ROOT / "output" / "regress" / "test", ROOT / "output" / "test" / "m2" / "reference.mid")


if __name__ == "__main__":
    main()
