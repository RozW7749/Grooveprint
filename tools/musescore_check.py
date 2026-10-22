"""用 MuseScore 命令行导入 MIDI，核对速度与小节数是否与文件内写入的一致（PRD V1 的一部分）。

用法：python tools/musescore_check.py output/歌曲/drums.mid [--mscz]
  --mscz：同时导出 .mscz，方便直接在 MuseScore 打开；摇摆段落（analysis.json 的 swing_bars）在起点加
          "Swing"、结束处加"Straight"谱面文字（带 MuseScore 回放摇摆参数）。MIDI 无法携带这类文字（M8 试验）
"""
import argparse
import json
import re
import zipfile
import subprocess
import sys
import tempfile
from pathlib import Path

import mido

MUSESCORE = r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"


def expected(mid_path):
    mf = mido.MidiFile(str(mid_path))
    tempo = next(m.tempo for t in mf.tracks for m in t if m.type == "set_tempo")
    sig = next(m for t in mf.tracks for m in t if m.type == "time_signature")
    bar_ticks = mf.ticks_per_beat * sig.numerator * 4 // sig.denominator
    total = max(sum(m.time for m in t) for t in mf.tracks)
    return mido.tempo2bpm(tempo), -(-total // bar_ticks)


SWING_RATIO = 66          # MuseScore 摇摆比例（%）：66 ≈ 三连音摇摆 2:1


GHOST_VELOCITY = 35       # 与 drumscribe/midi.py 一致


def add_marks(mscz: Path, swing_bars: list, bars: int):
    """在 .mscz 内的乐谱中插入 Swing / Straight 谱面文字。写法经 MuseScore 读入再另存验证：
    unit="eighth" 被识别并保留；平直由 MuseScore 自己写为 unit=""。"""
    marks = {}
    for a, z in swing_bars:
        marks[a] = ("Swing", "eighth")
        if z < bars:
            marks[z + 1] = ("Straight", "")
    with zipfile.ZipFile(mscz) as zf:
        names = zf.namelist()
        data = {n: zf.read(n) for n in names}
    name = next(n for n in names if n.endswith(".mscx"))
    x = data[name].decode("utf-8")
    starts = [m.start() for m in re.finditer(r"<Measure[ >]", x)]
    for bar in sorted(marks, reverse=True):             # 从后往前插，前面的位置不变
        if bar - 1 >= len(starts):
            continue
        i = starts[bar - 1]
        j = min(k for k in (x.find("<Chord>", i), x.find("<Rest>", i)) if k > 0)
        line = x.rfind("\n", 0, j) + 1
        pad = x[line:j]
        text, unit = marks[bar]
        x = (x[:line] + f'{pad}<StaffText>\n{pad}  <swing unit="{unit}" ratio="{SWING_RATIO}"/>\n'
             f"{pad}  <text>{text}</text>\n{pad}  </StaffText>\n" + x[line:])
    # 鬼音：军鼓（38）且力度为 GHOST_VELOCITY 的音符加括号
    x = re.sub(r"(<pitch>38</pitch>(?:(?!</Note>).)*?<velocity>%d</velocity>)" % GHOST_VELOCITY,
               r"<ghost>1</ghost>", x, flags=re.S)
    data[name] = x.encode("utf-8")
    with zipfile.ZipFile(mscz, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in names:
            zf.writestr(n, data[n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("midi", type=Path)
    ap.add_argument("--mscz", action="store_true")
    args = ap.parse_args()

    bpm, bars = expected(args.midi)
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "check.musicxml"
        subprocess.run([MUSESCORE, "-o", str(xml), str(args.midi)], capture_output=True)
        text = xml.read_text(encoding="utf-8")
    tempos = sorted({round(float(x), 2) for x in re.findall(r'<sound tempo="([0-9.]+)"', text)})
    got_bars = len(re.findall(r"<measure ", text))
    ok = bool(tempos) and abs(tempos[0] - bpm) < 0.6 and got_bars == bars
    print(f"{args.midi}：MuseScore 导入速度 {tempos}、小节数 {got_bars}；文件内 {bpm:.2f} / {bars} → "
          f"{'通过' if ok else '不符'}")
    if args.mscz:
        mscz = args.midi.with_suffix(".mscz")
        subprocess.run([MUSESCORE, "-o", str(mscz), str(args.midi)], capture_output=True)
        ana = args.midi.parent / "analysis.json"
        if ana.exists():
            add_marks(mscz, json.loads(ana.read_text(encoding="utf-8")).get("swing_bars", []), bars)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
