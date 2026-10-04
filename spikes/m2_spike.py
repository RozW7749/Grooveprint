"""M2 转写验证（spike，一次性实验脚本，不属于正式产品代码）。

用法：python spikes/m2_spike.py 歌曲.mp3 output/歌曲/drums.wav [输出目录]
  第 1 个参数：原曲；第 2 个参数：M1 分离出的鼓轨
  第 3 个参数（可选）：输出目录，默认为鼓轨所在目录下的 m2/

对三种输入分别跑 ADTOF：
  mix         原混音
  stem        鼓轨
  mix+3stem   原混音 + 3 倍鼓轨（test 上 F 值最高的方案，倍数在 2~4 之间结果几乎不变）

产出：
  - adtof_<方案>.mid：转写结果（未量化，MIDI 速度为默认 120 BPM，在 MuseScore 中小节线不代表真实小节）
  - audition_<方案>.wav：原曲 + 按转写结果合成的打击声，用来试听核对
  - act_<方案>.npy：模型激活值缓存，供 m2_eval.py 复用
  - 终端打印：各方案对比统计；librosa 粗估速度及按它画出的几段 4/4 鼓谱
    （粗估速度只用于显示，不写入 MIDI；正式测速在 M3）
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from adtof_pytorch import FRAME_RNN_THRESHOLDS, LABELS_5, PeakPicker, activations_to_pretty_midi, transcribe_to_midi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drumscribe.audio import load_audio  # noqa: E402

SR = 44100
STEM_GAIN = 3.0
NAMES = {35: "BD 底鼓", 38: "SD 军鼓", 47: "TT 嗵鼓", 42: "HH 踩镲", 49: "CY 吊镲"}
TAB_ORDER = [49, 42, 38, 47, 35]  # 从上到下与常见鼓谱一致
TOL = 0.05  # 方案间一致度的容差：±50ms，与 PRD V5 一致


def activations(wav_path, cache):
    if cache.exists():
        return np.load(cache)
    act = transcribe_to_midi(str(wav_path), "unused.mid", return_activations=True, device="cuda")[0]
    np.save(cache, act)
    return act


def pick(act):
    peaks = PeakPicker(thresholds=FRAME_RNN_THRESHOLDS, fps=100).pick(act, labels=LABELS_5)[0]
    return {k: np.array(v) for k, v in peaks.items()}


def match_f(a, b):
    """把两组击点按 ±TOL 一一配对，返回 F-measure。"""
    used = np.zeros(len(b), bool)
    hit = 0
    for t in a:
        if len(b) == 0:
            break
        d = np.abs(b - t)
        d[used] = np.inf
        j = d.argmin()
        if d[j] <= TOL:
            used[j] = True
            hit += 1
    return 2 * hit / (len(a) + len(b)) if len(a) + len(b) else 1.0


def synth_hits(peaks, n):
    """把击点渲染成简单的合成打击声，每种鼓件音色可区分。"""
    rng = np.random.default_rng(0)
    out = np.zeros(n)

    def env(dur, decay):
        t = np.arange(int(dur * SR)) / SR
        return t, np.exp(-t * decay)

    t, e = env(0.25, 14); kick = np.sin(2 * np.pi * (45 + 90 * np.exp(-t * 35)) * t) * e
    t, e = env(0.18, 22); snare = (0.7 * rng.standard_normal(len(t)) + 0.5 * np.sin(2 * np.pi * 200 * t)) * e
    t, e = env(0.3, 10); tom = np.sin(2 * np.pi * 140 * t) * e
    t, e = env(0.05, 90); hh = np.diff(rng.standard_normal(len(t) + 1)) * 0.25 * e
    t, e = env(0.8, 5); cym = np.diff(rng.standard_normal(len(t) + 1)) * 0.2 * e
    sounds = {35: kick, 38: snare, 47: tom, 42: hh, 49: cym}
    for k, times in peaks.items():
        s = sounds[k]
        for tt in times:
            i = int(tt * SR)
            j = min(n, i + len(s))
            if i < n:
                out[i:j] += s[: j - i]
    return out


def write_audition(song, peaks, path):
    hits = synth_hits(peaks, len(song))
    hits /= np.abs(hits).max() + 1e-9
    mix = 0.5 * song / (np.abs(song).max() + 1e-9) + 0.5 * hits
    sf.write(str(path), np.stack([mix, mix], 1) / (np.abs(mix).max() * 1.05), SR, subtype="PCM_16")


def print_tab(peaks, beats, start_beat, n_bars=2):
    """按 4/4、16 分网格打印 n_bars 小节。节拍来自 librosa，只作粗略参考。"""
    b0, b1 = start_beat, start_beat + 4 * n_bars
    if b1 >= len(beats):
        return
    t0 = beats[b0]
    print(f"  —— 从 {int(t0 // 60)}:{t0 % 60:04.1f} 开始 ——")
    for k in TAB_ORDER:
        cells = []
        for b in range(b0, b1):
            span = beats[b + 1] - beats[b]
            slot = ["-"] * 4
            for tt in peaks[k]:
                pos = (tt - beats[b]) / span * 4
                s = int(round(pos))
                if -0.5 <= pos < 3.5 and 0 <= s < 4:
                    slot[s] = "x" if k != 47 else "o"
            cells.append("".join(slot))
        bars = ["".join(cells[i:i + 4]) for i in range(0, len(cells), 4)]
        print(f"  {NAMES[k][:2]} |" + "|".join(bars) + "|")


def main(song_path, stem_path, out_dir=None):
    out_dir = Path(out_dir) if out_dir else Path(stem_path).parent / "m2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 混音与鼓轨走同一条 ffmpeg 解码路径，保证逐采样对齐后才能相加
    mix = load_audio(song_path, SR, 1)[0]
    stem = load_audio(stem_path, SR, 1)[0]
    n = min(len(mix), len(stem))
    mix, stem = mix[:n], stem[:n]
    variants = {"mix": mix, "stem": stem, f"mix+{STEM_GAIN:g}stem": mix + STEM_GAIN * stem}

    results = {}
    for name, sig in variants.items():
        print(f"转写：{name} ……")
        wav = out_dir / f"in_{name}.wav"
        if not wav.exists():
            sf.write(str(wav), sig / (np.abs(sig).max() * 1.05), SR, subtype="PCM_16")
        peaks = pick(activations(wav, out_dir / f"act_{name}.npy"))
        results[name] = peaks
        activations_to_pretty_midi({k: list(v) for k, v in peaks.items()}).write(str(out_dir / f"adtof_{name}.mid"))
        write_audition(mix, peaks, out_dir / f"audition_{name}.wav")

    names = list(results)
    best = names[-1]
    print(f"\n时长 {n / SR:.1f} 秒。各鼓件击点数，以及与 {best} 的一致度 F：")
    print(f"  {'鼓件':<8}" + "".join(f"{k:>14}" for k in names)
          + "".join(f"{'F(' + k + ')':>14}" for k in names[:-1]))
    for k in LABELS_5:
        counts = "".join(f"{len(results[v][k]):>14}" for v in names)
        agree = "".join(f"{match_f(results[v][k], results[best][k]):>14.2f}" for v in names[:-1])
        print(f"  {NAMES[k]:<8}{counts}{agree}")

    tempo, beats = librosa.beat.beat_track(y=mix, sr=SR, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    print(f"\n粗估速度 ≈ {tempo:.1f} BPM（librosa 默认参数，仅用于下面的鼓谱显示；正式测速在 M3）")
    for name in reversed(names):
        print(f"\n【{name}】鼓谱片段（x=击打，o=嗵鼓，按 4/4 显示）")
        for frac in (0.15, 0.45, 0.75):
            start = int(len(beats) * frac) // 4 * 4
            print_tab(results[name], beats, start)

    print(f"\n文件已写入：{out_dir.resolve()}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
