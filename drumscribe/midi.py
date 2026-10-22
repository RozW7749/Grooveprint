"""写鼓 MIDI（M4）：GM 鼓映射（按细分类别，见 kit.py），channel 10。输入为已量化的音符列表。

- 拍号按网格写入（4/4、3/4、6/8）；恒速写一个速度，变速则每小节写一次速度。
- 量化后的音符都在网格上，MuseScore 导入时不会再按"人工演奏"自行重测速度
  （test 曾因此显示 115、test2 却显示 120，见 log.md）。
"""
from pathlib import Path

import mido
import numpy as np

from .grid import Grid
from .kit import gm_note
from .score import Note

TPB = 480                         # 每四分音符 tick 数
SLOT_TICKS = TPB // 12            # 1 格 = 1/12 四分音符（见 grid.SLOTS_PER_QUARTER）
NOTE_TICKS = TPB // 8             # 平直音符的时值：半个 16 分音符
DRUM_CHANNEL = 9                  # 即 MIDI 第 10 通道
GHOST_VELOCITY = 35               # 鬼音力度；其余音符 ≥ 50，tools/musescore_check.py 据此给鬼音加括号


def write_drum_midi(notes: list[Note], grid: Grid, path) -> int:
    """写出 MIDI，返回小节数。"""
    bar_ticks = grid.slots_per_bar * SLOT_TICKS
    events = []                                   # (tick, 顺序, 消息)；顺序：速度 0、note_off 1、note_on 2
    tempos = grid.bar_tempos()
    if grid.steady or not tempos:
        events.append((0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(grid.bpm))))
    else:
        last = None
        for i, bpm in enumerate(tempos):
            if last is None or abs(bpm - last) > 0.005 * last:      # 变化不足 0.5% 的不重复写
                events.append((i * bar_ticks, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))))
                last = bpm
    for n in notes:
        tick = n.slot * SLOT_TICKS
        vel = GHOST_VELOCITY if n.sub == "SD_ghost" else int(np.clip(50 + 77 * n.strength, 1, 127))
        note = gm_note(n.cls, n.sub)
        events.append((tick, 2, mido.Message("note_on", channel=DRUM_CHANNEL, note=note, velocity=vel)))
        # 连音音符时值占满一个连音单位：时值过短时 MuseScore 导入会把三连音拆成"音符 + 休止"的杂乱组合（M8 试验）
        length = NOTE_TICKS if n.unit == 3 else n.unit * SLOT_TICKS - 10
        events.append((tick + length, 1,
                       mido.Message("note_off", channel=DRUM_CHANNEL, note=note, velocity=0)))
    events.sort(key=lambda e: (e[0], e[1]))

    mf = mido.MidiFile(ticks_per_beat=TPB)
    track = mido.MidiTrack()
    mf.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Drums", time=0))
    track.append(mido.MetaMessage("time_signature", numerator=grid.meter[0], denominator=grid.meter[1], time=0))
    now = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - now))
        now = tick
    end = (now // bar_ticks + 1) * bar_ticks
    track.append(mido.MetaMessage("end_of_track", time=end - now))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(path))
    return end // bar_ticks
