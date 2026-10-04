"""写鼓 MIDI（M4 最小版）：GM 鼓映射，channel 10。输入为已量化的音符列表。

量化后的 MIDI 音符都在网格上，MuseScore 导入时不会再按"人工演奏"自行重测速度
（test 曾因此显示 115、test2 却显示 120，见 log.md）。
"""
from pathlib import Path

import mido
import numpy as np

from .grid import Grid
from .score import SLOTS_PER_BEAT, Note

TPB = 480                         # 每拍 tick 数
GM_NOTE = {"BD": 36, "SD": 38, "TT": 47, "HH": 42, "CY": 49}
DRUM_CHANNEL = 9                  # 即 MIDI 第 10 通道


def write_drum_midi(notes: list[Note], grid: Grid, path) -> int:
    """写出 MIDI，返回小节数。"""
    slot_ticks = TPB // SLOTS_PER_BEAT
    events = []
    for n in notes:
        tick = n.slot * slot_ticks
        vel = int(np.clip(40 + 87 * n.strength, 1, 127))
        events.append((tick, 1, GM_NOTE[n.cls], vel))
        events.append((tick + slot_ticks // 2, 0, GM_NOTE[n.cls], 0))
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
    return end // bar_ticks
