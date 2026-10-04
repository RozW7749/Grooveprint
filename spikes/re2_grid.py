"""re2：测速 + 强拍相位 + 16 分量化，写出可在 MuseScore 中直接阅读的鼓 MIDI（spike，M3/M4 最小版）。

用法：python spikes/re2_grid.py 歌曲.mp3 鼓轨.wav 输出目录

步骤：
  1 转写：mix / stem / mix+3stem 三种输入各跑一次 ADTOF（激活值缓存在输出目录）
  2 测速：用 mix+3stem 的全部击点做自相关得候选速度，再做恒速精确拟合，并分段检查是否恒速
  3 相位：在 8 种半拍偏移中打分（正拍击点多、军鼓在 2/4 拍、底鼓在第 1 拍），打印前两名
  4 写 MIDI：三个版本共用同一套速度与小节网格；4/4；第一个强拍前的音符落入补齐的弱起小节；16 分量化
  5 自检：用 MuseScore 命令行导入每个 MIDI，核对速度与小节数，同时导出 .mscz 方便直接打开
假设：全曲恒速、全曲 4/4（test2 已验证恒速；变速与拍号识别留给正式 M3）。
"""
import re
import subprocess
import sys
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m2_spike as M2  # noqa: E402
from drumscribe.audio import load_audio  # noqa: E402

MUSESCORE = r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"
TPB = 480                      # 每拍 tick 数
STEM_GAIN = 3.0
CLASS_ORDER = [35, 38, 47, 42, 49]                  # ADTOF 输出顺序
GM_OUT = {35: 36, 38: 38, 47: 47, 42: 42, 49: 49}   # 35 → 36（Bass Drum 1，更通用）
NAMES = {35: "BD", 38: "SD", 47: "TT", 42: "HH", 49: "CY"}


# ---------- 1 转写 ----------
def transcribe_variants(song, stem, out_dir):
    mix = load_audio(song, M2.SR, 1)[0]
    drums = load_audio(stem, M2.SR, 1)[0]
    n = min(len(mix), len(drums))
    mix, drums = mix[:n], drums[:n]
    variants = {"mix": mix, "stem": drums, f"mix+{STEM_GAIN:g}stem": mix + STEM_GAIN * drums}
    acts = {}
    for name, sig in variants.items():
        wav = out_dir / f"in_{name}.wav"
        if not wav.exists():
            sf.write(str(wav), sig / (np.abs(sig).max() * 1.05), M2.SR, subtype="PCM_16")
        acts[name] = M2.activations(wav, out_dir / f"act_{name}.npy")
    return acts, n / M2.SR


# ---------- 2 测速 ----------
def estimate_tempo(peaks, duration):
    """击点序列自相关得候选，再在候选附近做恒速拟合（使底鼓+军鼓贴合 8 分网格）。"""
    fps = 100
    train = np.zeros(int(duration * fps) + 1)
    for times in peaks.values():
        train[np.clip((times * fps).astype(int), 0, len(train) - 1)] = 1
    ac = np.correlate(train, train, "full")[len(train) - 1:]
    lags = np.arange(int(fps * 60 / 240), int(fps * 60 / 60) + 1)       # 60~240 BPM
    order = lags[np.argsort(ac[lags])[::-1]]
    cands = []
    for lag in order:
        bpm = 60 * fps / lag
        if all(abs(bpm - c) / c > 0.03 for c, _ in cands):
            cands.append((bpm, int(ac[lag])))
        if len(cands) == 5:
            break
    print("  自相关候选（BPM, 强度）：" + "  ".join(f"{b:.1f}({s})" for b, s in cands))

    anchor = np.sort(np.concatenate([peaks[35], peaks[38]]))
    coarse = cands[0][0]
    grid = np.arange(coarse * 0.97, coarse * 1.03, 0.01)
    devs = [_grid_fit(anchor, b)[1] for b in grid]
    bpm = float(grid[int(np.argmin(devs))])
    phase, dev = _grid_fit(anchor, bpm)
    print(f"  恒速拟合：{bpm:.2f} BPM，底鼓+军鼓距 8 分网格中位偏差 {dev:.1f} ms")
    for lo in range(0, int(duration), 30):
        seg = anchor[(anchor >= lo) & (anchor < lo + 30)]
        if len(seg) >= 20:
            local = grid[int(np.argmin([_grid_fit(seg, b)[1] for b in grid[::5]])) * 5]
            print(f"    {lo // 60}:{lo % 60:02d} 起 30 秒局部速度 {local:.1f}")
    return bpm, phase


def _grid_fit(times, bpm):
    """返回 (8 分网格相位 秒, 击点到网格的中位偏差 ms)。"""
    e8 = 30 / bpm
    phase = (np.angle(np.exp(2j * np.pi * times / e8).mean()) / (2 * np.pi) * e8) % e8
    r = (times - phase) / e8
    return phase, float(np.median(np.abs(r - np.round(r))) * e8 * 1000)


# ---------- 3 相位 ----------
def choose_downbeat(peaks, bpm, phase):
    """8 种半拍偏移打分，返回小节起点相位（秒）。位置 0~7 为一小节内的 8 分格，偶数为正拍。"""
    e8 = 30 / bpm
    idx = {k: np.round((v - phase) / e8).astype(int) for k, v in peaks.items()}
    results = []
    for k in range(8):
        pos = {c: (i - k) % 8 for c, i in idx.items()}
        allpos = np.concatenate(list(pos.values()))
        score = (0.25 * (np.sum(allpos % 2 == 0) - np.sum(allpos % 2 == 1))
                 + np.sum(np.isin(pos[38], [2, 6])) - 0.5 * np.sum(np.isin(pos[38], [0, 4]))
                 + np.sum(pos[35] == 0) + 0.5 * np.sum(pos[35] == 4))
        results.append((float(score), k))
    results.sort(reverse=True)
    (s1, k1), (s2, k2) = results[0], results[1]
    print(f"  第一名：偏移 {k1} 个 8 分（得分 {s1:.0f}）；第二名：偏移 {k2} 个 8 分（得分 {s2:.0f}）")
    return phase + k1 * e8


# ---------- 4 写 MIDI ----------
def write_midi(peaks, act, bpm, bar0, path):
    """bar0：任意一个小节起点（秒）。往前推到不晚于第一个击点，使弱起音符落在补齐的第 1 小节。"""
    beat = 60 / bpm
    bar = 4 * beat
    first = min(v.min() for v in peaks.values() if len(v))
    start = bar0 - np.ceil((bar0 - first + 0.02) / bar) * bar     # 第 1 小节起点，可能早于音频开头
    sixteenth = TPB // 4
    events, devs = [], []
    for ci, k in enumerate(CLASS_ORDER):
        seen = set()
        for t in peaks[k]:
            pos = (t - start) / (beat / 4)
            q = int(round(pos))
            devs.append(abs(pos - q) * beat / 4 * 1000)
            if q in seen:
                continue
            seen.add(q)
            frame = int(np.clip(round(t * 100), 0, len(act) - 1))
            vel = int(np.clip(40 + 87 * act[frame, ci], 1, 127))
            events.append((q * sixteenth, "on", GM_OUT[k], vel))
            events.append((q * sixteenth + sixteenth // 2, "off", GM_OUT[k], 0))
    events.sort(key=lambda e: (e[0], e[1] == "on"))   # 同一时刻先 off 再 on

    mf = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name="Drums", time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    now = 0
    for tick, kind, note, vel in events:
        msg = "note_on" if kind == "on" else "note_off"
        tr.append(mido.Message(msg, channel=9, note=note, velocity=vel, time=tick - now))
        now = tick
    last_bar_end = (now // (4 * TPB) + 1) * 4 * TPB
    tr.append(mido.MetaMessage("end_of_track", time=last_bar_end - now))
    mf.save(str(path))
    n_bars = last_bar_end // (4 * TPB)
    return start, n_bars, float(np.median(devs)), float(np.percentile(devs, 95))


def print_bars(peaks_by_name, bpm, start, times):
    beat = 60 / bpm
    bar = 4 * beat
    for t in times:
        b = int((t - start) // bar)
        t0 = start + b * bar
        print(f"\n  第 {b + 1} 小节（{int(t0 // 60)}:{t0 % 60:04.1f}）  列：" + " / ".join(peaks_by_name))
        for k in [49, 42, 38, 47, 35]:
            cells = []
            for name, peaks in peaks_by_name.items():
                s = ["-"] * 16
                for x in peaks[k]:
                    q = int(round((x - t0) / (beat / 4)))
                    if 0 <= q < 16:
                        s[q] = "o" if k == 47 else "x"
                cells.append("|".join("".join(s[i:i + 4]) for i in range(0, 16, 4)))
            print(f"    {NAMES[k]} |" + "|    |".join(cells) + "|")


# ---------- 5 自检 ----------
def musescore_check(mid, expect_bpm, expect_bars):
    xml = mid.with_suffix(".musicxml")
    for out in (xml, mid.with_suffix(".mscz")):
        subprocess.run([MUSESCORE, "-o", str(out), str(mid)], capture_output=True)
    text = xml.read_text(encoding="utf-8")
    tempos = sorted({round(float(x), 2) for x in re.findall(r'<sound tempo="([0-9.]+)"', text)})
    bars = len(re.findall(r"<measure ", text))
    ok = tempos and abs(tempos[0] - expect_bpm) < 0.6 and bars == expect_bars
    print(f"  {mid.name:<24} MuseScore 导入：速度 {tempos}  小节数 {bars}（预期 {expect_bpm:.2f} / {expect_bars}）"
          f" → {'通过' if ok else '不符'}")
    xml.unlink()


def main(song, stem, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("步骤1 转写（mix / stem / mix+3stem）……")
    acts, duration = transcribe_variants(song, stem, out_dir)
    peaks = {name: M2.pick(a) for name, a in acts.items()}
    ref_name = f"mix+{STEM_GAIN:g}stem"

    print(f"\n步骤2 测速（基于 {ref_name} 的击点；三个版本共用结果）")
    bpm, phase = estimate_tempo(peaks[ref_name], duration)

    print("\n步骤3 强拍相位（8 种半拍偏移）")
    bar0 = choose_downbeat(peaks[ref_name], bpm, phase)

    print("\n步骤4 写 MIDI（4/4，16 分量化）")
    written = []
    for name in ["mix", "stem", ref_name]:
        path = out_dir / f"drums_{name}.mid"
        start, n_bars, dev50, dev95 = write_midi(peaks[name], acts[name], bpm, bar0, path)
        written.append((path, n_bars))
        print(f"  {path.name:<24} {n_bars} 小节；量化偏移 中位 {dev50:.1f} ms / 95 分位 {dev95:.1f} ms")
    print(f"  第 1 小节起点 = 音频 {start:+.3f} s（MIDI 0 点对应音频此处）")

    print_bars(peaks, bpm, start, [16.0, 26.5, 57.0])

    print("\n步骤5 MuseScore 导入自检")
    for path, n_bars in written:
        musescore_check(path, bpm, n_bars)
    print(f"\n文件已写入：{out_dir.resolve()}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
