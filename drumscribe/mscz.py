"""导出 MuseScore 谱（.mscz）：用本机 MuseScore 导入 drums.mid 另存，再补上 MIDI 带不了的记号。

- 摇摆段落：起点插入"Swing"、结束处插入"Straight"谱面文字（带 MuseScore 回放摇摆参数）。
  写法经 MuseScore 读入再另存验证：unit="eighth" 被识别并保留；平直由 MuseScore 自己写为 unit=""。
  MIDI 的 marker / text / cue 文字事件 MuseScore 都不导入（M8 试验）。
- 鬼音：军鼓（GM 38）且力度为 GHOST_VELOCITY 的音符加括号（<ghost>1</ghost>）。
找不到 MuseScore 时跳过，不影响 MIDI 输出。可用环境变量 MUSESCORE 指定可执行文件路径。
"""
import logging
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from .midi import GHOST_VELOCITY

log = logging.getLogger(__name__)

SWING_RATIO = 66          # MuseScore 摇摆比例（%）：66 ≈ 三连音摇摆 2:1
CANDIDATES = [r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
              "/Applications/MuseScore 4.app/Contents/MacOS/mscore", "mscore", "musescore"]


def find_musescore() -> str | None:
    for c in [os.environ.get("MUSESCORE", "")] + CANDIDATES:
        if c and (Path(c).exists() or shutil.which(c)):
            return c
    return None


def export_mscz(midi_path: Path, swing_bars: list, bars: int, musescore: str | None = None) -> Path | None:
    musescore = musescore or find_musescore()
    if not musescore:
        log.info("  未找到 MuseScore，跳过 .mscz（可设置环境变量 MUSESCORE）")
        return None
    mscz = Path(midi_path).with_suffix(".mscz")
    # 去掉可能继承来的 Qt 平台变量：MuseScore 本身是 Qt 程序，QT_QPA_PLATFORM=offscreen 时导出会失败
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    subprocess.run([musescore, "-o", str(mscz), str(midi_path)], capture_output=True, timeout=300, env=env)
    if not mscz.exists():
        log.warning("  MuseScore 导出 .mscz 失败")
        return None
    add_marks(mscz, swing_bars, bars)
    return mscz


def add_marks(mscz: Path, swing_bars: list, bars: int):
    """在 .mscz 内的乐谱中插入 Swing / Straight 谱面文字，并给鬼音加括号。"""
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
    # 鬼音：在 </Note> 之前插入 <ghost>，保留音符原有内容
    # （曾误写成替换整段匹配内容，鬼音音符的音高与力度被删掉，2026-10-23 修正）
    pattern = r"(<pitch>38</pitch>(?:(?!</Note>).)*?<velocity>%d</velocity>)" % GHOST_VELOCITY
    x = re.sub(pattern, lambda m: m.group(1) + "<ghost>1</ghost>", x, flags=re.S)
    data[name] = x.encode("utf-8")
    with zipfile.ZipFile(mscz, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in names:
            zf.writestr(n, data[n])
