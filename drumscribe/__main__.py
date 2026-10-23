"""命令行入口：python -m drumscribe 歌曲.mp3 [-o 输出目录]

流程：分轨（drums.wav）→ 转写（混音+3×鼓轨）→ 节拍与小节网格 → 量化 → 后处理 → 细分（DrumSep）→ 写 MIDI（drums.mid）
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

from .audio import load_audio, save_wav
from .grid import build_grid
from .midi import write_drum_midi
from .postprocess import postprocess
from .subdivide import load_or_separate, subdivide
from .score import quantize
from .separate import SEP_MODELS, load_separator, separate_drums
from .transcribe import SAMPLERATE, build_input, load_transcriber, transcribe


def main(argv=None):
    parser = argparse.ArgumentParser(prog="drumscribe", description="从歌曲中分离鼓轨并转写为鼓 MIDI")
    parser.add_argument("input", type=Path, help="输入音频（MP3 或 WAV）")
    parser.add_argument("-o", "--out", type=Path, default=Path("output"), help="输出目录（默认 ./output）")
    parser.add_argument("--reuse-stem", action="store_true", help="输出目录里已有 drums.wav 时跳过分轨")
    parser.add_argument("--no-post", action="store_true", help="跳过后处理（用于对比）")
    parser.add_argument("--sep-model", default="htdemucs", choices=SEP_MODELS, help="鼓分轨模型（默认 htdemucs）")
    parser.add_argument("--no-subdivide", action="store_true", help="跳过镲片/嗵鼓细分（不运行 DrumSep）")
    parser.add_argument("--no-ride", action="store_true",
                        help="本曲没有 ride：计时的吊镲类音符改记为开镲（半开踩镲计时常被误判为 ride）")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("drumscribe")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    song_dir = args.out / args.input.stem
    drums_path = song_dir / "drums.wav"
    log.info(f"输入：{args.input}\n设备：{device}\n输出目录：{song_dir}")
    t0 = time.time()

    # 1. 分轨
    if args.reuse_stem and drums_path.exists():
        log.info(f"[1/4] 复用已有鼓轨：{drums_path}")
    else:
        model = load_separator(args.sep_model)
        assert model.samplerate == SAMPLERATE
        mix_stereo = load_audio(args.input, model.samplerate, model.audio_channels)
        log.info(f"[1/4] 分轨（时长 {mix_stereo.shape[1] / model.samplerate:.1f} 秒）……")
        drums = separate_drums(model, mix_stereo, device)
        save_wav(drums_path, drums, model.samplerate)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    # 2. 转写
    # 混音与鼓轨必须走同一条解码/降为单声道的路径：ffmpeg 的立体声→单声道增益与直接取平均不同，
    # 混用会悄悄改变"3 倍"的比例（重构时踩过，见 log.md）
    log.info("[2/4] 转写……")
    mix_mono = load_audio(args.input, SAMPLERATE, 1)[0]
    drums_mono = load_audio(drums_path, SAMPLERATE, 1)[0]
    audio = build_input(mix_mono, drums_mono)
    hits = transcribe(load_transcriber(device), audio, device)
    log.info("  击点数：" + "  ".join(f"{k}={len(v)}" for k, v in hits.times.items()))
    # 量化前的原始击点（音频时间，秒）：评估"转写本身"时用，不受测速/量化影响
    (song_dir / "hits_raw.json").write_text(json.dumps(
        {k: [round(float(t), 4) for t in v] for k, v in hits.times.items()}), encoding="utf-8")

    # 3. 节拍、拍号与小节网格（Beat This! 在原混音上运行）
    log.info("[3/4] 节拍与小节网格……")
    grid = build_grid(mix_mono, SAMPLERATE, hits.times, len(audio) / SAMPLERATE, device)
    meter = f"{grid.meter[0]}/{grid.meter[1]}"
    log.info(f"  {grid.bpm:.2f} BPM（四分音符），{meter}，第 1 小节起点 = 音频 {grid.bar_start:+.3f} 秒")

    # 4. 量化、后处理、写 MIDI
    notes, stats = quantize(hits, grid)
    log.info(f"[4/4] 量化：{len(notes)} 个音符（偏移 中位 {stats['dev_median_ms']:.1f} ms / "
             f"95 分位 {stats['dev_p95_ms']:.1f} ms）")
    if stats["swing_bars"]:
        log.info("  摇摆（按平直 8 分记谱）：第 " + "、".join(f"{a}~{b}" if a != b else f"{a}" for a, b in stats["swing_bars"])
                 + " 小节")
    if any(stats["tuplet_beats"].values()):
        log.info(f"  连音：8 分三连 {stats['tuplet_beats']['triplet']} 拍，6 连音 {stats['tuplet_beats']['sextuplet']} 拍")
    if not args.no_post:
        notes = postprocess(notes, hits, grid)
    if not args.no_subdivide:
        log.info("  细分：DrumSep 鼓件分离……")
        stems = load_or_separate(drums_path, song_dir / "drumsep.npy", device, args.reuse_stem)
        notes = subdivide(notes, grid, stems, no_ride=args.no_ride, hits=hits)
    midi_path = song_dir / "drums.mid"
    bars = write_drum_midi(notes, grid, midi_path)
    log.info(f"  写 MIDI：{midi_path}（{bars} 小节，{len(notes)} 个音符）")
    # 分析结果：MIDI 0 点对应音频的 bar_start 秒，供评估把 MIDI 换算回音频时间
    (song_dir / "analysis.json").write_text(json.dumps({
        "input": str(args.input), "bpm": round(grid.bpm, 3), "meter": meter, "steady": grid.steady,
        "bar_start": round(grid.bar_start, 4), "bars": bars, "notes": len(notes),
        "postprocess": not args.no_post, "swing_bars": stats["swing_bars"],
        "tuplet_beats": stats["tuplet_beats"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"完成，用时 {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    sys.exit(main())
