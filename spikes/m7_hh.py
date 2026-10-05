"""M7 试验（spike）：踩镲开 / 闭 / 脚踩的特征（第二版）。

用法：python spikes/m7_hh.py   （需先跑过 spikes/m7_drumsep.py，复用其 DrumSep 缓存 drumsep.npy）

第一版用"击打后 120~300ms 固定窗口"的余音比，密集 16 分踩镲时混入下一击，真实录音上分不开。
本版特征（均取自 DrumSep 踩镲轨，参考击点处）：
  余音 decay：起音后到下一次踩镲/吊镲击打之前（最长 150ms）的能量 / 起音能量
  尖锐度 crest：起音 20ms 内峰值 / 起音 45ms 内均方根（脚踩无鼓棒瞬态，应较钝）
  击前残留 pre：击打前 45ms 能量 / 起音能量（开镲余音被脚踩截断时高）
  相对音量 rel：起音能量 / 本曲踩镲击打起音能量中位数
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spikes"))
from m7_drumsep import STEMS, FAMILY_OF, references  # noqa: E402

SR = 44100


def rms(x, a, b):
    seg = x[max(int(a * SR), 0):max(int(b * SR), 0)]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


def hh_features(hh, t, t_next):
    att = rms(hh, t - 0.005, t + 0.03) + 1e-9
    end = min(t + 0.03 + 0.15, t_next - 0.01)
    decay = rms(hh, t + 0.03, end) / att if end - (t + 0.03) >= 0.03 else np.nan
    seg = hh[max(int((t - 0.005) * SR), 0):int((t + 0.015) * SR)]
    crest = float(np.max(np.abs(seg))) / (rms(hh, t - 0.005, t + 0.04) + 1e-9) if len(seg) else np.nan
    pre = rms(hh, t - 0.05, t - 0.005) / att
    return {"decay": decay, "crest": crest, "pre": pre, "att": att}


def main():
    feats = defaultdict(list)                  # (数据集, 细类) → [特征]
    for name, stem_wav, subs in references():
        cache = stem_wav.with_name("drumsep.npy")
        if not cache.exists():
            continue
        stems = dict(zip(STEMS, np.load(cache)))
        hh = stems["hh"].astype(np.float32).mean(0)
        cym_times = np.sort([t for t, s in subs if FAMILY_OF[s] in ("HH", "CY")])
        rows = []
        for t, s in subs:
            if FAMILY_OF[s] != "HH":
                continue
            later = cym_times[cym_times > t + 0.02]
            f = hh_features(hh, t, later[0] if len(later) else t + 1)
            rows.append((s, f))
        med = np.median([f["att"] for _, f in rows]) if rows else 1
        for s, f in rows:
            f["rel"] = f["att"] / med
            feats[(name[0], s)].append(f)

    for key in ("decay", "crest", "pre", "rel"):
        print(f"\n【{key}】分位数 10 / 50 / 90")
        for (ds, s), r in sorted(feats.items()):
            v = np.array([x[key] for x in r], float)
            v = v[~np.isnan(v)]
            if len(v):
                print(f"  {ds} {s:<10} n={len(v):>4}  " + " ".join(f"{q:6.2f}" for q in np.percentile(v, [10, 50, 90])))


if __name__ == "__main__":
    main()
