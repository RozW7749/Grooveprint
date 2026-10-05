"""后处理规则的逐条消融实验（spike）：每条规则单独开 / 全部开，用参考谱打分。

用法：python spikes/post_ablation.py 歌曲.mp3 output/歌曲/drums.wav 参考谱.mscz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drumscribe.audio import load_audio  # noqa: E402
from drumscribe.evaluate import compare, load_slots  # noqa: E402
from drumscribe.grid import build_grid  # noqa: E402
from drumscribe.postprocess import RULES, postprocess  # noqa: E402
from drumscribe.score import quantize, slots_per_bar  # noqa: E402
from drumscribe.transcribe import SAMPLERATE, build_input, load_transcriber, transcribe  # noqa: E402


def to_slots(notes):
    slots = {}
    for n in notes:
        slots.setdefault(n.slot, set()).add(n.cls)
    return slots


def main(song, stem, ref_path):
    mix = load_audio(song, SAMPLERATE, 1)[0]
    audio = build_input(mix, load_audio(stem, SAMPLERATE, 1)[0])
    hits = transcribe(load_transcriber("cuda"), audio, "cuda")
    grid = build_grid(mix, SAMPLERATE, hits.times, len(audio) / SAMPLERATE, "cuda")
    notes, _ = quantize(hits, grid)
    spb = slots_per_bar(grid)
    ref = load_slots(ref_path)[0]
    offset = compare(ref, to_slots(notes), spb)["offset"]

    def row(label, rules):
        res = compare(ref, to_slots(postprocess(notes, hits, grid, rules)), spb, offset)
        a = res["all"]
        per = "  ".join(f"{c} {res[c]['f']:.3f}({res[c]['fp']}/{res[c]['fn']})" for c in ("TT", "HH", "CY"))
        print(f"  {label:<22} F {a['f']:.3f}  多音 {a['fp']:>3}  丢音 {a['fn']:>3}  "
              f"V4 {res['v4']['rate']:.1%}   {per}")

    print("方案                     整体                          V4       各类 F(多音/丢音)")
    row("无后处理", [])
    for r in RULES:
        row(f"仅 {r}", [r])
    row("全部规则", RULES)
    for r in RULES:
        row(f"全部 − {r}", [x for x in RULES if x != r])


if __name__ == "__main__":
    main(*sys.argv[1:4])
