"""把文本参考鼓谱（如 test2_drums.txt）转成参考答案 MIDI。

用法：python tests/references/txt2mid.py 文本谱.txt 输出.mid [速度BPM，默认 120]
格式见文本谱文件头；位置后缀 g 表示幽灵音（力度 35），其余力度 100。只支持 4/4。
"""
import sys
from pathlib import Path

import mido

TPB = 480
GM = {"BD": 36, "SD": 38, "HC": 42, "HO": 46, "HP": 44, "CR": 49, "RD": 51, "T1": 48, "T2": 47, "FT": 43}


def parse(path):
    """返回 {小节号: [(位置, 鼓件, 是否幽灵音)]}，以及总小节数。"""
    bars, last = {}, 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        head, *parts = [p.strip() for p in line.split("|")]
        lo, _, hi = head.partition("-")
        lo, hi = int(lo), int(hi or lo)
        last = max(last, hi)
        if parts == ["rest"]:
            continue
        notes = []
        for p in parts:
            inst, pos = p.split(":")
            for x in pos.split(","):
                x = x.strip()
                notes.append((int(x.rstrip("g")), inst.strip(), x.endswith("g")))
        for b in range(lo, hi + 1):
            bars[b] = notes
    return bars, last


def main(src, dst, bpm=120.0):
    bars, n = parse(src)
    ev = []
    for b, notes in bars.items():
        for pos, inst, ghost in notes:
            t = (b - 1) * 4 * TPB + pos * TPB // 4
            ev.append((t, 1, GM[inst], 35 if ghost else 100))
            ev.append((t + TPB // 8, 0, GM[inst], 0))
    ev.sort(key=lambda e: (e[0], e[1]))
    mf = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(float(bpm)), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    now = 0
    for t, on, note, vel in ev:
        tr.append(mido.Message("note_on" if on else "note_off", channel=9, note=note, velocity=vel, time=t - now))
        now = t
    tr.append(mido.MetaMessage("end_of_track", time=n * 4 * TPB - now))
    mf.save(dst)
    print(f"{n} 小节，{sum(len(v) for v in bars.values())} 个音符 → {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
