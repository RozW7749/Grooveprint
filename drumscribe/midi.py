"""写鼓 MIDI（M4 最小版）：16 分量化，GM 鼓映射，channel 10。

量化后的 MIDI 音符都在网格上，MuseScore 导入时不会再按"人工演奏"自行重测速度
（test 曾因此显示 115、test2 却显示 120，见 log.md）。
"""
from pathlib import Path

import mido
import numpy as np

from .grid import Grid
from .transcribe import DrumHits

TPB = 480                         # 每拍 tick 数
GM_NOTE = {"BD": 36, "SD": 38, "TT": 47, "HH": 42, "CY": 49}
DRUM_CHANNEL = 9                  # 即 MIDI 第 10 通道


def write_drum_midi(hits: DrumHits, grid: Grid, path) -> dict:
    """返回统计信息：小节数、量化偏移（中位 / 95 分位，ms）。"""
    step = grid.beat / 4                      # 16 分音符时长（秒）
    sixteenth = TPB // 4
    events, devs = [], []
    for name, note in GM_NOTE.items():
        used = set()
        for t, s in zip(hits.times[name], hits.strength[name]):
            pos = (t - grid.bar_start) / step
            q = int(round(pos))
            devs.append(abs(pos - q) * step * 1000)
            if q in used:                      # 同一格同一鼓件只保留一个
                continue
            used.add(q)
            vel = int(np.clip(40 + 87 * s, 1, 127))
            events.append((q * sixteenth, 1, note, vel))
            events.append((q * sixteenth + sixteenth // 2, 0, note, 0))
    events.sort(key=lambda e: (e[0], e[1]))   # 同一时刻先 note_off 再 note_on

    mf = mido.MidiFile(ticks_per_beat=TPB)
    track = mido.MidiTrack()
    mf.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Drums", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(grid.bpm), time=0))
    track.append(mido.MetaMessage("time_signature", numerator=grid.beats_per_bar, denominator=4, time=0))
    now = 0
    for tick, is_on, note, vel in events:
        kind = "note_on" if is_on else "note_off"
        track.append(mido.Message(kind, channel=DRUM_CHANNEL, note=note, velocity=vel, time=tick - now))
        now = tick
    bar_ticks = grid.beats_per_bar * TPB
    end = (now // bar_ticks + 1) * bar_ticks
    track.append(mido.MetaMessage("end_of_track", time=end - now))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(path))
    return {"bars": end // bar_ticks,
            "dev_median_ms": float(np.median(devs)) if devs else 0.0,
            "dev_p95_ms": float(np.percentile(devs, 95)) if devs else 0.0}
