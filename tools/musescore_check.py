"""用 MuseScore 命令行导入 MIDI，核对速度与小节数是否与文件内写入的一致（PRD V1 的一部分）。

用法：python tools/musescore_check.py output/歌曲/drums.mid [--mscz]
  --mscz：重新导出 .mscz（与主程序相同，见 drumscribe/mscz.py；主程序默认已导出）
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import mido

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drumscribe.mscz import export_mscz, find_musescore  # noqa: E402

MUSESCORE = find_musescore()


def expected(mid_path):
    mf = mido.MidiFile(str(mid_path))
    tempo = next(m.tempo for t in mf.tracks for m in t if m.type == "set_tempo")
    sig = next(m for t in mf.tracks for m in t if m.type == "time_signature")
    bar_ticks = mf.ticks_per_beat * sig.numerator * 4 // sig.denominator
    total = max(sum(m.time for m in t) for t in mf.tracks)
    return mido.tempo2bpm(tempo), -(-total // bar_ticks)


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
        ana = args.midi.parent / "analysis.json"
        swing = json.loads(ana.read_text(encoding="utf-8")).get("swing_bars", []) if ana.exists() else []
        export_mscz(args.midi, swing, bars, MUSESCORE)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
