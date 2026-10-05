"""M7 试验（spike）：DrumSep 6 轨分离能否区分镲片细类与嗵鼓音高？

用法：python spikes/m7_drumsep.py [--only 名称片段]

做法：对测试套件已有的 Demucs 鼓轨（output/suite/A|B/<曲目>/drums.wav）跑 DrumSep，得到 6 轨（缓存为 .npy）。
在**参考答案**的每个踩镲/吊镲/嗵鼓击点处（大类已知，只看细分），从 6 轨提取特征：
  各轨在 [t-10ms, t+60ms] 的能量；踩镲轨余音比（t+120~300ms 能量 / 起音能量）；嗵鼓轨的主频
再用简单规则判细分，统计正确率与混淆。目的：判断分离质量是否足以支撑细分，以及哪些特征有用。
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from drumscribe.audio import load_audio  # noqa: E402
from drumscribe.drumsep import STEMS, load_drumsep, separate  # noqa: E402
from drumscribe.evaluate import gm_events_to_subs  # noqa: E402
from drumscribe.kit import FAMILY_OF  # noqa: E402
from run_suite import MDB, MDB_SUB, midi_events  # noqa: E402

SR = 44100


def stems_for(stem_wav, model, cache):
    if cache.exists():
        return dict(zip(STEMS, np.load(cache)))
    drums = load_audio(stem_wav, SR, 2)
    out = separate(model, drums, "cuda")
    np.save(cache, np.stack([out[s] for s in STEMS]).astype(np.float16))
    return out


def energy(sig, t, a, b):
    i, j = int((t + a) * SR), int((t + b) * SR)
    seg = sig[max(i, 0):max(j, 0)]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


def features(stems, t):
    mono = {k: v.mean(0) if v.ndim == 2 else v for k, v in stems.items()}
    e = {k: energy(mono[k], t, -0.01, 0.06) for k in STEMS}
    tail = energy(mono["hh"], t, 0.12, 0.30) / (e["hh"] + 1e-9)
    pre = energy(mono["hh"], t, -0.04, -0.005) / (e["hh"] + 1e-9)      # 起音前的残留（判断有无击打起音）
    return e, tail, pre


def tom_pitch(stems, t):
    seg = stems["toms"].mean(0)[int(t * SR):int((t + 0.15) * SR)]
    if len(seg) < 512:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 8192))
    freqs = np.fft.rfftfreq(8192, 1 / SR)
    band = (freqs > 50) & (freqs < 400)
    return float(freqs[band][np.argmax(spec[band])])


def references():
    """[(名称, 鼓轨路径, [(秒, 细分类别)])]：合成集用演奏版 MIDI，MDB 用细类标注。"""
    out = []
    for case in sorted((ROOT / "data" / "synth").iterdir()):
        stem = ROOT / "output" / "suite" / "A" / case.name / "drums.wav"
        if stem.exists():
            out.append(("A:" + case.name, stem, gm_events_to_subs(midi_events(case / "performance.mid"))))
    # test：用户的人工抄录谱（MuseScore 导出，反复已展开）；对齐结果为 录音时间 = 谱面时间 − 0.505 秒（见 log.md M2）
    ref_mid = ROOT / "output" / "test" / "m2" / "reference.mid"
    stem = ROOT / "output" / "regress" / "test" / "drums.wav"
    if ref_mid.exists() and stem.exists():
        out.append(("T:test", stem, gm_events_to_subs(midi_events(ref_mid, -0.505))))
    for wav in sorted((MDB / "audio" / "full_mix").glob("*_MIX.wav")):
        name = wav.stem.replace("_MIX", "")
        stem = ROOT / "output" / "suite" / "B" / wav.stem / "drums.wav"
        subs = []
        for line in (MDB / "annotations" / "subclass" / f"{name}_subclass.txt").read_text().split("\n"):
            p = line.split()
            if len(p) == 2 and p[1] in MDB_SUB:
                subs.append((float(p[0]), MDB_SUB[p[1]]))
        if stem.exists():
            out.append(("B:" + name.replace("MusicDelta_", ""), stem, subs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    model = load_drumsep("cuda")
    rows = defaultdict(list)                   # 细分类别 → [(特征...)]
    for name, stem_wav, subs in references():
        if args.only not in name:
            continue
        print(f"{name} ……", flush=True)
        stems = stems_for(stem_wav, model, stem_wav.with_name("drumsep.npy"))
        for t, sub in subs:
            fam = FAMILY_OF[sub]
            if fam in ("HH", "CY", "TT"):
                e, tail, pre = features(stems, t)
                rows[sub].append({"set": name[0], "e": e, "tail": tail, "pre": pre,
                                  "pitch": tom_pitch(stems, t) if fam == "TT" else 0.0})

    print("\n各细类击点处 6 轨能量占比（中位数）、踩镲余音比、起音前残留比：")
    for sub in sorted(rows):
        r = rows[sub]
        share = {k: np.median([x["e"][k] / (sum(x["e"].values()) + 1e-9) for x in r]) for k in STEMS}
        print(f"  {sub:<10} n={len(r):>4}  " + " ".join(f"{k} {share[k]:.2f}" for k in STEMS)
              + f"  余音 {np.median([x['tail'] for x in r]):.2f}  起音前 {np.median([x['pre'] for x in r]):.2f}"
              + (f"  主频中位 {np.median([x['pitch'] for x in r]):.0f}Hz" if sub.startswith("TT") else ""))

    print("\n简单规则的正确率（大类已知）：")
    for fam, rule in (("CY", lambda x: "CY_ride" if x["e"]["ride"] > x["e"]["crash"] else "CY_crash"),
                      ("HH-CY", None)):
        if rule is None:
            continue
        for s in ("A", "B", "T"):
            conf = Counter()
            for sub, r in rows.items():
                if FAMILY_OF[sub] == fam:
                    for x in r:
                        if x["set"] == s:
                            truth = "CY_ride" if sub == "CY_bell" else sub
                            conf[(truth, rule(x))] += 1
            tot = sum(conf.values())
            if tot:
                ok = sum(n for (a, b), n in conf.items() if a == b)
                print(f"  {fam} ride/crash（{s}）：{ok}/{tot} = {ok / tot:.0%}  混淆 {dict(conf)}")
    json.dump({k: v for k, v in rows.items()}, open(ROOT / "output" / "m7_features.json", "w"), default=float)
    print("特征已存：output/m7_features.json（供调规则用）")


if __name__ == "__main__":
    main()
