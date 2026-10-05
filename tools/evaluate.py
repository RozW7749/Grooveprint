"""用参考谱给转写 MIDI 打分。

用法：python tools/evaluate.py 参考谱.mscz(或.mid) output/歌曲/drums.mid
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drumscribe.evaluate import beat_slots, compare, format_result, load_slots  # noqa: E402


def main(ref_path, est_path):
    ref, spb, ref_bpm, meter = load_slots(ref_path)
    est, _, est_bpm, est_meter = load_slots(est_path)
    if ref_bpm and est_bpm and abs(ref_bpm - est_bpm) > 0.01 * ref_bpm:
        print(f"警告：速度不一致（参考 {ref_bpm:.2f}，转写 {est_bpm:.2f}），逐格比对不可靠")
    if meter != est_meter:
        print(f"警告：拍号不一致（参考 {meter}，转写 {est_meter}）")
    print(format_result(compare(ref, est, spb, beat_unit=beat_slots(meter))))


if __name__ == "__main__":
    main(*sys.argv[1:3])
