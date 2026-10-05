"""M7 试验（spike）：用音色区分开镲 / ride / crash——在 Demucs 鼓轨的高频段（4~16kHz）测频谱平坦度与集中度。

开镲是噪声型"刷"声（平坦度高），ride 有音高感的"叮"声（频谱有峰、平坦度低），crash 宽带且更响更长。
DrumSep 在 test2 上把开镲分到了 ride/crash 轨（踩镲轨能量比改不回来），故改为直接看鼓轨的音色。
用法：python spikes/m7_timbre.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from drumscribe.audio import load_audio  # noqa: E402
from drumscribe.evaluate import gm_events_to_subs  # noqa: E402
from drumscribe.kit import FAMILY_OF  # noqa: E402
from run_suite import MDB, MDB_SUB, midi_events  # noqa: E402

SR = 44100
N = 2048
FREQS = np.fft.rfftfreq(N, 1 / SR)
BAND = (FREQS >= 4000) & (FREQS <= 16000)


def timbre(x, t):
    """击点后 10~56ms（避开起音瞬态）的高频频谱平坦度、谱峰集中度（最大 / 均值）。"""
    i = int((t + 0.01) * SR)
    seg = x[i:i + N]
    if len(seg) < N:
        return None
    p = np.abs(np.fft.rfft(seg * np.hanning(N))) ** 2
    b = p[BAND] + 1e-12
    flat = float(np.exp(np.mean(np.log(b))) / np.mean(b))
    peak = float(np.max(b) / np.mean(b))
    return flat, peak


def collect(label, drums_wav, events, want):
    x = load_audio(drums_wav, SR, 1)[0]
    out = []
    for t, s in events:
        if s in want:
            f = timbre(x, t)
            if f:
                out.append((label, s, *f))
    return out


def main():
    rows = []
    want = {"HH_open", "HH_closed", "CY_ride", "CY_crash"}
    for wav in sorted((MDB / "audio" / "full_mix").glob("*_MIX.wav")):
        name = wav.stem.replace("_MIX", "")
        ev = []
        for line in (MDB / "annotations" / "subclass" / f"{name}_subclass.txt").read_text().split("\n"):
            p = line.split()
            if len(p) == 2 and p[1] in MDB_SUB:
                ev.append((float(p[0]), MDB_SUB[p[1]]))
        rows += collect("MDB", ROOT / "output" / "suite" / "B" / wav.stem / "drums.wav", ev, want)
    ref = gm_events_to_subs(midi_events(ROOT / "output" / "test" / "m2" / "reference.mid", -0.505))
    rows += collect("test", ROOT / "output" / "regress" / "test" / "drums.wav", ref, want)
    # 无参考的两首：取最终输出中标为吊镲类的音符（test2 用户确认无 ride，应多为开镲；test3 有 ride 与 crash）
    for d in ("test2re4", "test3re2"):
        ana = json.loads((ROOT / "output" / d / "analysis.json").read_text(encoding="utf-8"))
        ev = [(t, "输出吊镲类") for t, s in gm_events_to_subs(midi_events(ROOT / "output" / d / "drums.mid", ana["bar_start"]))
              if FAMILY_OF[s] == "CY"]
        rows += collect(d, ROOT / "output" / d / "drums.wav", ev, {"输出吊镲类"})

    print("高频平坦度 / 谱峰集中度 分位数 10 / 50 / 90")
    for label in ("MDB", "test", "test2re4", "test3re2"):
        for s in ("HH_closed", "HH_open", "CY_ride", "CY_crash", "输出吊镲类"):
            v = np.array([(f, p) for lb, ss, f, p in rows if lb == label and ss == s])
            if len(v):
                fq, pq = np.percentile(v[:, 0], [10, 50, 90]), np.percentile(v[:, 1], [10, 50, 90])
                print(f"  {label:<9}{s:<10} n={len(v):>4}  平坦度 " + " ".join(f"{q:.2f}" for q in fq)
                      + "   集中度 " + " ".join(f"{q:5.0f}" for q in pq))


if __name__ == "__main__":
    main()
