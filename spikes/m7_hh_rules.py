"""M7 试验（spike）：在 MDB 上为踩镲开 / 闭 / 脚踩搜索简单阈值规则，用 test 独立验证，合成集仅作参考。

规则形式（可解释、无训练模型）：
  开镲：余音 ≥ d_open 且 相对音量 ≥ r_open
  脚踩：（非开镲）击前残留 ≥ p_pedal 且 余音 ≤ d_pedal
  其余：闭镲
目标：三类召回率的平均（闭镲占绝大多数，直接看正确率会偏向"全判闭镲"）。
合成集不参与调参：采样音源的闭镲余音偏长、尖锐度量级不同，与真实录音差异大。
"""
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spikes"))
from m7_drumsep import STEMS, FAMILY_OF, references  # noqa: E402
from m7_hh import hh_features  # noqa: E402

CLASSES = ("HH_closed", "HH_open", "HH_pedal")


def collect():
    data = defaultdict(list)                 # 数据集 → [(细类, 特征)]
    for name, stem_wav, subs in references():
        cache = stem_wav.with_name("drumsep.npy")
        if not cache.exists():
            continue
        hh = dict(zip(STEMS, np.load(cache)))["hh"].astype(np.float32).mean(0)
        cym = np.sort([t for t, s in subs if FAMILY_OF[s] in ("HH", "CY")])
        rows = []
        for t, s in subs:
            if FAMILY_OF[s] == "HH":
                later = cym[cym > t + 0.02]
                rows.append((s, hh_features(hh, t, later[0] if len(later) else t + 1)))
        med = np.median([f["att"] for _, f in rows]) if rows else 1
        for s, f in rows:
            f["rel"] = f["att"] / med
            data[name[0]].append((s, f))
    return data


def classify(f, p):
    d = f["decay"] if not np.isnan(f["decay"]) else 0.0
    if d >= p["d_open"] and f["rel"] >= p["r_open"]:
        return "HH_open"
    if f["pre"] >= p["p_pedal"] and d <= p["d_pedal"]:
        return "HH_pedal"
    return "HH_closed"


def score(rows, p):
    conf = Counter((s, classify(f, p)) for s, f in rows)
    recalls = []
    for c in CLASSES:
        n = sum(v for (a, _), v in conf.items() if a == c)
        if n:
            recalls.append(conf[(c, c)] / n)
    acc = sum(conf[(c, c)] for c in CLASSES) / max(1, sum(conf.values()))
    return float(np.mean(recalls)), acc, conf


def main():
    data = collect()
    grid = {"d_open": [0.35, 0.45, 0.55, 0.65], "r_open": [0.0, 0.8, 1.0, 1.2, 1.5],
            "p_pedal": [0.2, 0.3, 0.4, 0.5, 9.9], "d_pedal": [0.25, 0.35, 0.5]}
    # 目标：闭镲保留率 ≥ 95%（误判为开镲/脚踩 ≤ 5%）的前提下，开镲与脚踩召回率的平均最大。
    # 初版用"三类平均召回"：MDB 上闭镲大量被误判，test 上整体正确率从 95% 跌到 11%（712 个闭镲误判 668 个）。
    def objective(p):
        _, _, conf = score(data["B"], p)
        keep = conf[("HH_closed", "HH_closed")] / max(1, sum(v for (a, _), v in conf.items() if a == "HH_closed"))
        rec = [conf[(c, c)] / max(1, sum(v for (a, _), v in conf.items() if a == c)) for c in ("HH_open", "HH_pedal")]
        return (keep >= 0.95, np.mean(rec), keep)
    grid = {"d_open": [0.35, 0.45, 0.55, 0.65, 0.8, 1.0, 1.3], "r_open": [0.0, 1.0, 1.5, 2.0, 2.5, 3.0],
            "p_pedal": [0.3, 0.5, 0.7, 1.0, 9.9], "d_pedal": [0.15, 0.25, 0.35]}
    best = max((dict(zip(grid, v)) for v in itertools.product(*grid.values())), key=objective)
    print("MDB 上选出的规则：", best)
    base = {"d_open": 99, "r_open": 99, "p_pedal": 99, "d_pedal": 0}   # 全判闭镲（现状）
    for ds in ("B", "T", "A"):
        if not data[ds]:
            continue
        b, ba, _ = score(data[ds], base)
        r, ra, conf = score(data[ds], best)
        print(f"\n[{ds}]{'（调参用）' if ds == 'B' else '（独立验证）' if ds == 'T' else '（仅参考）'}"
              f"  三类平均召回 {b:.0%} → {r:.0%}；正确率 {ba:.0%} → {ra:.0%}")
        for c in CLASSES:
            n = sum(v for (a, _), v in conf.items() if a == c)
            if n:
                print(f"   {c:<10}({n:>4}) → " + "  ".join(f"{o} {conf[(c, o)]}" for o in CLASSES if conf[(c, o)]))


if __name__ == "__main__":
    main()
