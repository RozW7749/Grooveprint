"""M8 试验（spike）：每拍内击点的位置分布——平直 / 摇摆（shuffle）/ 三连音。

用法：python spikes/m8_subdiv.py
拍点：由输出 MIDI 的速度表换算回音频时间（每个四分音符一拍；6/8 曲目跳过）。
击点：hits_raw.json 中所有鼓件的原始击点（30ms 内去重）。
每拍内位置 φ = (t − 拍起点) / 拍长；统计：
  - 反拍位置：拍内恰有"拍头 + 1 个后半拍击点"的拍，后者的 φ 分布（平直 ≈ 0.50，摇摆 2:1 ≈ 0.67，3:1 ≈ 0.75 与 16 分重合）
  - 落在三连位置（1/3、2/3，±0.04）与落在 16 分位置（1/4、1/2、3/4，±0.04）的击点数
"""
import json
import sys
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def beat_times(out_dir):
    ana = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    if ana["meter"] == "6/8":
        return None, ana
    mf = mido.MidiFile(str(out_dir / "drums.mid"))
    tpb = mf.ticks_per_beat
    tempo_changes, tick = [], 0
    end = 0
    for msg in mido.merge_tracks(mf.tracks):
        tick += msg.time
        end = tick
        if msg.type == "set_tempo":
            tempo_changes.append((tick, msg.tempo))
    beats, sec, last_tick, tempo, i = [], 0.0, 0, 500000, 0
    for b in range(0, end + tpb, tpb):
        while i < len(tempo_changes) and tempo_changes[i][0] <= b:
            sec += mido.tick2second(tempo_changes[i][0] - last_tick, tpb, tempo)
            last_tick, tempo = tempo_changes[i]
            i += 1
        beats.append(ana["bar_start"] + sec + mido.tick2second(b - last_tick, tpb, tempo))
    return np.array(beats), ana


def onsets(out_dir):
    raw = json.loads((out_dir / "hits_raw.json").read_text(encoding="utf-8"))
    t = np.sort(np.concatenate([np.array(v, dtype=float) for v in raw.values() if v]))
    keep = [t[0]] if len(t) else []
    for x in t[1:]:
        if x - keep[-1] > 0.03:
            keep.append(x)
    return np.array(keep)


def analyze(name, out_dir):
    beats, ana = beat_times(out_dir)
    if beats is None:
        return
    on = onsets(out_dir)
    off, n16, n3 = [], 0, 0
    for a, b in zip(beats[:-1], beats[1:]):
        L = b - a
        phi = (on[(on >= a - 0.08 * L) & (on < b - 0.08 * L)] - a) / L
        n16 += np.sum(np.min(np.abs(phi[:, None] - np.array([0.25, 0.5, 0.75])[None]), axis=1) <= 0.04) if len(phi) else 0
        n3 += np.sum(np.min(np.abs(phi[:, None] - np.array([1 / 3, 2 / 3])[None]), axis=1) <= 0.04) if len(phi) else 0
        head = np.abs(phi) <= 0.08
        rest = phi[~head]
        if head.any() and len(rest) == 1 and rest[0] >= 0.4:
            off.append(rest[0])
    off = np.array(off)
    hist = np.histogram(off, bins=[0.4, 0.46, 0.54, 0.62, 0.71, 0.79, 0.92])[0] if len(off) else []
    med = np.median(off) if len(off) else float("nan")
    print(f"{name:<22} {ana['bpm']:6.1f}BPM  单反拍拍 {len(off):4d}  中位 φ {med:.2f}  "
          f"分布[.40 .46 .54 .62 .71 .79] {list(hist)}  16分位 {n16:4d}  三连位 {n3:4d}")


def main():
    for d in ("output/regress_b2/test", "output/test2re11"):
        analyze(Path(d).parts[-1] if "re" in d else "test", ROOT / d)
    for d in sorted((ROOT / "output/suite/A").iterdir()):
        analyze("A " + d.name, d)
    for d in sorted((ROOT / "output/suite/B").iterdir()):
        analyze("B " + d.name.replace("MusicDelta_", "").replace("_MIX", ""), d)


if __name__ == "__main__":
    main()
