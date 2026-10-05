"""生成合成测试集 A：每个用例输出"参考答案 MIDI + 渲染好的 MP3 + 元信息"。

用法：python tests/make_synth.py [输出目录，默认 data/synth]

- 参考答案（reference.mid）：鼓谱严格在网格上，带正确拍号与速度变化，是评分的标准答案。
- 演奏版（内部）：鼓与伴奏按速度表换算成秒，加入时间抖动（σ=6ms）与力度起伏，再用 FluidSynth +
  MuseScore 自带的 MS Basic 音色库渲染，最后转成 MP3（连同 MP3 编码延迟一起模拟）。
- meta.json：速度、拍号、小节数、首个强拍时间等，用于评估测速/拍号/强拍。
同一随机种子下结果完全可复现。
"""
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
FLUIDSYNTH = ROOT / "third_party/fluidsynth/fluidsynth-v2.6.1-win10-x64-cpp11/bin/fluidsynth.exe"
SOUNDFONT = Path(r"C:\Program Files\MuseScore 4\sound\MS Basic.sf3")
FFMPEG = Path(sys.prefix) / "Library/bin/ffmpeg.exe"
TPB = 480
SR = 44100

# GM 鼓音符
BD, SD, XS = 36, 38, 37                   # 底鼓、军鼓、边击
HHC, HHP, HHO = 42, 44, 46                # 闭镲、脚踩闭镲、开镲
T_HI, T_MID, T_LOW, T_FLOOR = 48, 47, 45, 43
CRASH, RIDE, BELL = 49, 51, 53
VEL = {"x": 100, "X": 122, "g": 45, "o": 100}


@dataclass
class Pattern:
    """一小节的鼓型。step：每格多少 tick（16 分 = 120，三连 8 分 = 160，8 分 = 240）。
    rows：GM 音符 → 字符串，x 普通、X 重音、g 轻音、- 休止；字符串长度 × step = 小节长度。"""
    step: int
    rows: dict

    def events(self):
        for note, s in self.rows.items():
            for i, ch in enumerate(s):
                if ch != "-":
                    yield i * self.step, note, VEL[ch]


@dataclass
class Case:
    name: str
    desc: str
    meter: tuple                       # (分子, 分母)
    tempo: list                        # [(起始小节序号, BPM), ...]
    bars: list                         # 每小节一个 Pattern（含加花）
    chords: list = field(default_factory=lambda: [48, 43, 45, 41])   # 每小节和弦根音（循环）
    distractor: bool = False           # 是否加入密集 16 分合成器（诱发嗵鼓误报）
    swing: bool = False

    @property
    def bar_ticks(self):
        n, d = self.meter
        return n * TPB * 4 // d


# ---------------- 节奏型 ----------------
def P(step, **rows):
    names = {"BD": BD, "SD": SD, "XS": XS, "HH": HHC, "HP": HHP, "HO": HHO, "TH": T_HI, "TM": T_MID,
             "TL": T_LOW, "TF": T_FLOOR, "CR": CRASH, "RD": RIDE, "BL": BELL}
    return Pattern(step, {names[k]: v for k, v in rows.items()})


def with_crash(p: Pattern) -> Pattern:
    """第一拍加 crash，同时去掉第一拍的计时镲片（右手去打 crash）。"""
    rows = dict(p.rows)
    n = len(next(iter(rows.values())))
    rows[CRASH] = "X" + "-" * (n - 1)
    for cym in (HHC, RIDE, BELL):
        if cym in rows:
            rows[cym] = "-" + rows[cym][1:]
    return Pattern(p.step, rows)


def structure(groove, fill, n_bars, phrase=8, crash_every=8, intro_crash=True):
    """n_bars 小节：每 phrase 小节最后一小节换成加花，每 crash_every 小节第一拍加 crash。"""
    bars = []
    for i in range(n_bars):
        p = fill if (i + 1) % phrase == 0 else groove
        if (i % crash_every == 0) and (i > 0 or intro_crash):
            p = with_crash(p)
        bars.append(p)
    return bars


EIGHT_BEAT = P(120, HH="x-x-x-x-x-x-x-x-", SD="----X-------X---", BD="x-------x-x-----")
FILL_16 = P(120, SD="----xxxx--------", TH="--------xx------", TM="----------xx----", TF="------------xxxx",
            BD="x---------------")
CASES = [
    Case("A01_8beat_120", "4/4 120 BPM 八分踩镲摇滚（基线）", (4, 4), [(0, 120)],
         structure(EIGHT_BEAT, FILL_16, 32)),
    Case("A02_fast_193", "4/4 193 BPM 快歌：前半 8-beat，后半 2-beat（底鼓正拍、军鼓反拍）", (4, 4), [(0, 193)],
         structure(P(120, HH="x-x-x-x-x-x-x-x-", SD="----X-------X---", BD="x-------x-------"),
                   P(120, SD="x-x-x-x-xxxx----", TF="------------x-x-", BD="x---------------"), 24)
         + structure(P(120, CR="x-------x-------", SD="--X---X---X---X-", BD="x---x---x---x---"),
                     P(120, SD="x-x-x-x-xxxx----", TF="------------x-x-", BD="x---------------"), 24)),
    Case("A03_16beat_115", "4/4 115 BPM 双手 16 分踩镲（军鼓处无踩镲）", (4, 4), [(0, 115)],
         structure(P(120, HH="xgxg-gxgxgxg-gxg", SD="----X-------X---", BD="x-----x-x-----x-"), FILL_16, 32)),
    Case("A04_disco_118", "4/4 118 BPM disco：四分底鼓、反拍开镲、正拍脚踩闭镲", (4, 4), [(0, 118)],
         structure(P(120, HO="--x---x---x---x-", HP="x---x---x---x---", SD="----X-------X---", BD="x---x---x---x---"),
                   FILL_16, 32)),
    Case("A05_ride_128", "4/4 128 BPM ride 计时（四分打镲帽）+ 段落开头 crash", (4, 4), [(0, 128)],
         structure(P(120, RD="x-x-x-x-x-x-x-x-", BL="x---x---x---x---", SD="----X-------X---", BD="x-----x-x-------"),
                   FILL_16, 32, crash_every=4)),
    Case("A06_tomgroove_150", "4/4 150 BPM 底鼓+落地嗵齐奏，军鼓+嗵鼓齐奏加花", (4, 4), [(0, 150)],
         structure(P(120, TF="x-x-x-x-x-x-x-x-", BD="x---x---x---x---"),
                   P(120, SD="x-x-----x-x-----", TM="x-x-----x-x-----", BD="--x-------x-----"), 40, phrase=4)),
    Case("A07_waltz_3-4_140", "3/4 140 BPM", (3, 4), [(0, 140)],
         structure(P(120, HH="x-x-x-x-x-x-", SD="----X---X---", BD="x-----------"),
                   P(120, SD="xxxx--------", TM="----xx------", TF="------xx-x--", BD="x-----------"), 40)),
    Case("A08_68_ballad", "6/8 附点四分 = 60（四分 = 90）抒情", (6, 8), [(0, 90)],
         structure(P(240, HH="xxxxxx", SD="---X--", BD="x----x"),
                   P(120, SD="--------xxxx", TF="xx-xx-------", BD="x-----------"), 32, phrase=4)),
    Case("A09_pickup_108", "4/4 108 BPM 两拍弱起加花开头，段落间加花", (4, 4), [(0, 108)],
         [P(120, SD="--------x-x-xxxx", TF="------------x---", BD="----------------")]
         + structure(P(120, HH="x-x-x-x-x-x-x-x-", SD="----X-------X---", BD="x-----x---x-----"), FILL_16, 32)),
    Case("A10_tempo_change", "4/4 120 → 140 BPM（第 17 小节突变）", (4, 4), [(0, 120), (16, 140)],
         structure(EIGHT_BEAT, FILL_16, 32)),
    Case("A11_distractor_100", "4/4 100 BPM 8-beat + 密集 16 分合成器", (4, 4), [(0, 100)],
         structure(EIGHT_BEAT, FILL_16, 32), distractor=True),
    Case("A12_swing_160", "4/4 160 BPM 爵士摇摆：ride 摇摆节奏、2/4 拍脚踩闭镲（三连音网格）", (4, 4), [(0, 160)],
         structure(P(160, RD="x--x-xx--x-x", HP="---x-----x--", BD="g--g--g--g--", SD="--------g---"),
                   P(160, SD="x-xx-xx-x---", TM="---------x-x", BD="x-----------"), 32), swing=True),
]


# ---------------- 生成 ----------------
def tempo_at(case, bar):
    bpm = case.tempo[0][1]
    for b, t in case.tempo:
        if bar >= b:
            bpm = t
    return bpm


def tick_to_seconds(case):
    """返回把 (小节序号, 小节内 tick) 换算成秒的函数，以及各小节起点时间。"""
    starts, t = [], 0.0
    for i in range(len(case.bars)):
        starts.append(t)
        t += case.bar_ticks / TPB * 60 / tempo_at(case, i)
    return (lambda bar, tick: starts[bar] + tick / TPB * 60 / tempo_at(case, bar)), starts, t


def write_reference(case, path):
    mf = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name="Drums", time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=case.meter[0], denominator=case.meter[1], time=0))
    events = []
    for b, t in case.tempo:
        events.append((b * case.bar_ticks, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(t))))
    for i, p in enumerate(case.bars):
        for tick, note, vel in p.events():
            at = i * case.bar_ticks + tick
            events.append((at, 2, mido.Message("note_on", channel=9, note=note, velocity=vel)))
            events.append((at + 60, 1, mido.Message("note_off", channel=9, note=note, velocity=0)))
    now = 0
    for at, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
        tr.append(msg.copy(time=at - now))
        now = at
    end = len(case.bars) * case.bar_ticks
    tr.append(mido.MetaMessage("end_of_track", time=end - now))
    mf.save(str(path))


def write_performance(case, path, rng):
    """演奏版：所有事件换算到秒并加抖动，写成 120 BPM、每 tick ≈ 0.52ms 的 MIDI。"""
    to_sec, starts, total = tick_to_seconds(case)
    spt = 60 / 120 / 960                                  # 每 tick 秒数
    ev = []                                               # (秒, 顺序, 消息)

    def note(t, dur, ch, n, v):
        ev.append((t, 1, mido.Message("note_on", channel=ch, note=n, velocity=int(np.clip(v, 1, 127)))))
        ev.append((t + dur, 0, mido.Message("note_off", channel=ch, note=n, velocity=0)))

    for i, p in enumerate(case.bars):
        for tick, n, v in p.events():
            t = to_sec(i, tick) + rng.normal(0, 0.006)
            note(max(0.0, t), 0.1, 9, n, v + rng.normal(0, 8))

    # 伴奏：贝斯跟底鼓、和弦每小节一次；可选密集 16 分合成器
    ev += [(0, -1, mido.Message("program_change", channel=0, program=33)),
           (0, -1, mido.Message("program_change", channel=1, program=0 if case.swing else 29)),
           (0, -1, mido.Message("program_change", channel=2, program=81))]
    for i, p in enumerate(case.bars):
        root = case.chords[i % len(case.chords)]
        bar_len = starts[i + 1] - starts[i] if i + 1 < len(starts) else total - starts[i]
        for k in (0, 4, 7):
            note(starts[i], bar_len * 0.95, 1, root + 12 + k, 62)
        kicks = sorted({tick for tick, n, _ in p.events() if n == BD}) or [0]
        for tick in kicks:
            note(to_sec(i, tick) + rng.normal(0, 0.008), 0.25, 0, root - 12, 90)
        if case.distractor:
            step = case.bar_ticks // 16
            for j in range(16):
                note(to_sec(i, j * step), 0.08, 2, root + 24 + (0, 7, 12, 7)[j % 4], 95)

    mf = mido.MidiFile(ticks_per_beat=960)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    now = 0
    for t, _, msg in sorted(ev, key=lambda e: (e[0], e[1])):
        tick = int(round((t + 0.5) / spt))                # 整体后移 0.5 秒，留出开头的空白
        tr.append(msg.copy(time=tick - now))
        now = tick
    mf.save(str(path))
    return total


def render(perf_mid, mp3_path, seconds):
    wav = mp3_path.with_suffix(".wav")
    subprocess.run([str(FLUIDSYNTH), "-ni", "-q", "-F", str(wav), "-r", str(SR), "-g", "0.5",
                    str(SOUNDFONT), str(perf_mid)], check=True, capture_output=True)
    audio, sr = sf.read(str(wav))
    audio = audio[: int((seconds + 2.0) * sr)]
    audio = audio / (np.abs(audio).max() + 1e-9) * 0.9
    sf.write(str(wav), audio, sr, subtype="PCM_16")
    subprocess.run([str(FFMPEG), "-v", "error", "-y", "-i", str(wav), "-b:a", "192k", str(mp3_path)], check=True)
    wav.unlink()


def main(out_dir="data/synth"):
    out_dir = ROOT / out_dir
    for i, case in enumerate(CASES):
        d = out_dir / case.name
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(1000 + i)
        write_reference(case, d / "reference.mid")
        seconds = write_performance(case, d / "performance.mid", rng)
        render(d / "performance.mid", d / f"{case.name}.mp3", seconds + 0.5)
        tempos = sorted({t for _, t in case.tempo})
        meta = {"name": case.name, "desc": case.desc, "meter": f"{case.meter[0]}/{case.meter[1]}",
                "tempo": case.tempo, "bars": len(case.bars), "first_bar_time": 0.5,
                "seconds": round(seconds, 2), "swing": case.swing}
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{case.name:<22} {meta['meter']:>4}  {'/'.join(map(str, tempos)):>8} BPM  "
              f"{len(case.bars):>3} 小节  {seconds:5.1f} 秒  {case.desc}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
