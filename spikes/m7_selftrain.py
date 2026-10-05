"""M7 试验（spike）：方案 B + C——按角色挑"种子"，在每首歌内部拟合小分类器，再判其余镲片类音符。

用法：python spikes/m7_selftrain.py
背景（m7_cluster.py）：歌内无监督聚类纯度不够；但用真实标签做歌内五折有监督分类，test2 可达 83%、test 92%
——特征够用，缺的是"告诉分类器哪片镲是哪片"。种子由演奏角色（方案 B）提供：
  crash 种子：落在小节第一拍、与底鼓同格、crash 轨占镲片三轨能量 ≥ 50%
  ride  种子：前后 1 小节内每小节 ≥3 个镲片类音符（计时）、ride 轨占比 ≥ 40% 且 ride > crash
  踩镲种子：踩镲轨占比 ≥ 80%，且当前输出为踩镲
每首歌用种子拟合逻辑回归（运行时临时拟合，不预先训练、不保存），概率 ≥ P_MIN 才改标签。
评估三类：HH（踩镲大类）/ RIDE / CRASH，与参考答案逐格比对。
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "spikes"))
from m7_cluster import best_offset, features, gm_slots  # noqa: E402
from drumscribe.drumsep import STEMS  # noqa: E402
from drumscribe.kit import FAMILY_OF  # noqa: E402

P_MIN = 0.85
MIN_SEEDS = 15
GUARD = sys.argv[1] if len(sys.argv) > 1 else "bd_sd"     # none / bd / bd_sd
LABEL = lambda sub: "HH" if FAMILY_OF[sub] == "HH" else ("RIDE" if sub in ("CY_ride", "CY_bell") else "CRASH")


def song(name, out_dir, ref_mid):
    ana = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    step = 60 / ana["bpm"] / 4
    spb = 16 if ana["meter"] == "4/4" else 12
    stems = {k: v.astype(np.float32).mean(0) for k, v in zip(STEMS, np.load(out_dir / "drumsep.npy"))}
    cym = stems["hh"] + stems["ride"] + stems["crash"]
    est, ref = gm_slots(out_dir / "drums.mid"), gm_slots(ref_mid)
    fam = lambda d: {s: {FAMILY_OF[x] for x in v} for s, v in d.items()}
    off = best_offset(fam(ref), fam(est))
    slots = sorted(s for s, v in est.items() if any(FAMILY_OF[x] in ("HH", "CY") for x in v))
    arr = np.array(slots)

    rows, crash_role = [], []
    for k, s in enumerate(slots):
        t = ana["bar_start"] + s * step
        t_next = ana["bar_start"] + slots[k + 1] * step if k + 1 < len(slots) else t + 1
        f = features(cym, stems, t, t_next)
        if f is None:
            continue
        hh, ride, crash = f[-3], f[-2], f[-1]
        cur = [x for x in est[s] if FAMILY_OF[x] in ("HH", "CY")]
        cur = LABEL(sorted(cur)[0]) if cur else None
        density = np.sum(np.abs(arr - s) <= spb) / 3
        seed = None
        if s % spb == 0 and "BD" in est[s] and crash >= 0.5:
            seed = "CRASH"
        elif density >= 3 and ride >= 0.4 and ride > crash:
            seed = "RIDE"
        elif hh >= 0.8 and cur == "HH":
            seed = "HH"
        r = [x for x in ref.get(s + off, ()) if FAMILY_OF[x] in ("HH", "CY")]
        truth = LABEL(r[0]) if len(r) == 1 else None
        rows.append((f, cur, seed, truth))
        # crash 的典型角色（方案 B）：小节第一拍、与底鼓（或军鼓）同格 → 单类判别不改动。
        # 不看 crash 轨占比：test2 中 DrumSep 把多数真 crash 的能量分到了踩镲轨（crash 轨占比常仅 0.1~0.3）
        partner = {"BD"} if GUARD == "bd" else {"BD", "SD"}
        crash_role.append(GUARD != "none" and s % spb == 0 and bool(partner & est[s]))

    X = StandardScaler().fit_transform(np.array([r[0] for r in rows]))
    seeds = [(i, r[2]) for i, r in enumerate(rows) if r[2]]
    seed_classes = Counter(c for _, c in seeds)
    print(f"\n===== {name}：{len(rows)} 个镲片类音符；种子 {dict(seed_classes)}")
    for c in seed_classes:
        tr = [rows[i][3] for i, cc in seeds if cc == c]
        print(f"    {c} 种子 {len(tr)} 个，真实构成 {dict(Counter(tr))}")
    # 保护：种子 < MIN_SEEDS 的类别不参与分类（其音符保持原标签）；概率 ≥ P_MIN 才改
    # （初版无此保护：test crash 种子仅 2 个，class_weight 平衡后放大 crash，三类正确率 98% → 90%）
    new = [r[1] for r in rows]
    usable = {c for c, n in seed_classes.items() if n >= MIN_SEEDS}
    if len(usable) >= 2:
        idx = [i for i, c in seeds if c in usable]
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[idx], [rows[i][2] for i in idx])
        proba = clf.predict_proba(X)
        for i, p in enumerate(proba):
            if rows[i][1] in usable and p.max() >= P_MIN:
                new[i] = clf.classes_[int(np.argmax(p))]
    print(f"    参与分类的类别：{sorted(usable)}")

    # 单类判别：只用踩镲种子描绘"本曲踩镲的音色范围"（Ledoit-Wolf 协方差的马氏距离）；
    # 当前标为吊镲类、且距离在种子自身距离 95% 分位（五折交叉计算，避免自己判自己）以内的 → 改回踩镲
    from sklearn.covariance import LedoitWolf
    from sklearn.model_selection import KFold
    hh_idx = np.array([i for i, c in seeds if c == "HH"])
    one = [r[1] for r in rows]
    if len(hh_idx) >= 30:
        cv_d = np.empty(len(hh_idx))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(hh_idx):
            lw = LedoitWolf().fit(X[hh_idx[tr]])
            cv_d[te] = lw.mahalanobis(X[hh_idx[te]])
        thr = np.percentile(cv_d, 95)
        lw = LedoitWolf().fit(X[hh_idx])
        d = lw.mahalanobis(X)
        for i, r in enumerate(rows):
            if r[1] in ("RIDE", "CRASH") and d[i] <= thr and not crash_role[i]:
                one[i] = "HH"
        cy = [i for i, r in enumerate(rows) if r[1] in ("RIDE", "CRASH")]
        print(f"    单类判别：门槛 {thr:.1f}；当前吊镲类 {len(cy)} 个中改回踩镲 {sum(one[i] == 'HH' for i in cy)} 个")
    ok = [p == r[3] for p, r in zip(one, rows) if r[3]]
    conf = Counter((r[3], p) for p, r in zip(one, rows) if r[3])
    print(f"  单类判别后：三类正确 {sum(ok)}/{len(ok)} = {np.mean(ok):.0%}；" +
          "；".join(f"{t}→" + "/".join(f"{p} {n}" for (tt, p), n in sorted(conf.items()) if tt == t)
                   for t in ("HH", "RIDE", "CRASH") if any(tt == t for tt, _ in conf)))
    for label, pred in (("当前输出", [r[1] for r in rows]), ("自学习后", new)):
        ok = [p == r[3] for p, r in zip(pred, rows) if r[3]]
        conf = Counter((r[3], p) for p, r in zip(pred, rows) if r[3])
        print(f"  {label}：三类正确 {sum(ok)}/{len(ok)} = {np.mean(ok):.0%}；" +
              "；".join(f"{t}→" + "/".join(f"{p} {n}" for (tt, p), n in sorted(conf.items()) if tt == t)
                       for t in ("HH", "RIDE", "CRASH") if any(tt == t for tt, _ in conf)))


def main():
    song("test2re4", ROOT / "output" / "test2re4", ROOT / "tests" / "references" / "test2_reference.mid")
    song("test", ROOT / "output" / "regress" / "test", ROOT / "output" / "test" / "m2" / "reference.mid")


if __name__ == "__main__":
    main()
