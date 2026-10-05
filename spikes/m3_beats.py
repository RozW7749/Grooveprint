"""M3 试验（spike）：Beat This! 节拍/强拍模型在测试集上的表现。

用法：python spikes/m3_beats.py [--only 名称片段]

对 A（合成）与 B（MDB）每个用例，在原混音上跑 Beat This!，得到拍点与强拍，推出：
  速度：拍点线性拟合；拍号：相邻强拍之间的拍数（众数）
与参考比较：速度判定（✓/×2/×½…）、拍号、拍点 F 与强拍 F（±70ms，节拍跟踪文献常用容差）。
现有方法（击点自相关）的速度判定取自 tests/results 中最新的基线，便于对照。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from beat_this.inference import Audio2Beats  # noqa: E402
from drumscribe.audio import load_audio  # noqa: E402
from drumscribe.evaluate import match_onsets  # noqa: E402
from run_suite import tempo_verdict  # noqa: E402

CKPT = ROOT / "third_party" / "beat_this" / "final0.ckpt"
TOL = 0.07


def analyze(model, audio_path):
    sig = load_audio(audio_path, 22050, 1)[0]
    beats, downbeats = model(sig, 22050)
    bpm = robust_bpm(beats)
    counts = [int(np.sum((beats >= a - 0.01) & (beats < b - 0.01))) for a, b in zip(downbeats[:-1], downbeats[1:])]
    meter = Counter(counts).most_common(1)[0][0] if counts else 0
    return np.asarray(beats), np.asarray(downbeats), float(bpm), meter


def robust_bpm(beats):
    """在"拍间隔正常"（与中位间隔相差 <20%）的连续段落内各自线性拟合拍长，按段长加权平均。

    演进：按拍点顺序整体拟合会因漏拍错位（A02 193 → 151.5）；只用中位间隔受 50 帧/秒精度限制（A07 140 → 142.9）；
    按中位拍长分配序号会累积误差（110 → 111.9）；逐拍累加序号遇到多报的拍会整体偏移（A06 150 → 164.9）。
    """
    if len(beats) < 3:
        return 0.0
    d = np.diff(beats)
    period = np.median(d)
    ok = np.abs(d / period - 1) < 0.2
    periods, weights, start = [], [], None
    for i, good in enumerate(np.append(ok, False)):
        if good and start is None:
            start = i
        elif not good and start is not None:
            seg = beats[start:i + 1]
            if len(seg) >= 4:
                periods.append(np.polyfit(np.arange(len(seg)), seg, 1)[0])
                weights.append(len(seg))
            start = None
    return 60 / np.average(periods, weights=weights) if periods else 60 / period


def f_score(ref, est):
    hit = match_onsets(np.sort(ref), np.sort(est), TOL)
    return 2 * hit / (len(ref) + len(est)) if len(ref) + len(est) else None


def synth_reference(case_dir):
    """由 meta 的速度表重建参考拍点与强拍（演奏版整体后移 0.5 秒）。"""
    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    numer, denom = map(int, meta["meter"].split("/"))
    beats_per_bar = numer // 3 if denom == 8 and numer % 3 == 0 else numer     # 6/8 → 2 拍（附点四分）
    beat_quarters = 1.5 if denom == 8 and numer % 3 == 0 else 4 / denom
    tempo = dict((b, t) for b, t in meta["tempo"])
    t, bpm, beats, downbeats = meta["first_bar_time"], meta["tempo"][0][1], [], []
    for bar in range(meta["bars"]):
        bpm = tempo.get(bar, bpm)
        for k in range(beats_per_bar):
            (downbeats if k == 0 else beats).append(t)
            t += beat_quarters * 60 / bpm
    beats = np.sort(beats + downbeats)
    ref_bpm = meta["tempo"][0][1] * (1 / beat_quarters if beat_quarters != 1 else 1)
    return beats, np.array(downbeats), meta["tempo"], beats_per_bar, len(meta["tempo"]) > 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    model = Audio2Beats(checkpoint_path=str(CKPT), device="cuda")

    base = sorted((ROOT / "tests" / "results").glob("*baseline*.json"))
    old = {}
    if base:
        data = json.loads(base[-1].read_text(encoding="utf-8"))
        old = {r["name"]: r["tempo"] for suite in data.values() for r in suite}

    rows = []
    for case in sorted(p for p in (ROOT / "data" / "synth").iterdir() if p.is_dir() and args.only in p.name):
        beats, downs, bpm, meter = analyze(model, case / f"{case.name}.mp3")
        rb, rd, tempo, rmeter, changes = synth_reference(case)
        # 参考速度以"拍"计：6/8 的拍为附点四分
        ref_beat_bpm = 60 / np.median(np.diff(rb[: max(3, len(rb) // 2)]))
        rows.append(("A", case.name, ref_beat_bpm, bpm, "变速" if changes else tempo_verdict(bpm, ref_beat_bpm),
                     rmeter, meter, f_score(rb, beats), f_score(rd, downs), old.get(case.name, "?")))
    mdb = ROOT / "data" / "mdb"
    for wav in sorted((mdb / "audio" / "full_mix").glob("*_MIX.wav")):
        name = wav.stem.replace("_MIX", "")
        if args.only not in name:
            continue
        ann = np.array([[float(x) for x in ln.split()] for ln in
                        (mdb / "annotations" / "beats" / f"{name}_MIX.beats").read_text().split("\n") if ln.strip()])
        ref_bpm = 60 / np.polyfit(np.arange(len(ann)), ann[:, 0], 1)[0]
        beats, downs, bpm, meter = analyze(model, wav)
        rows.append(("B", name.replace("MusicDelta_", ""), ref_bpm, bpm, tempo_verdict(bpm, ref_bpm),
                     int(ann[:, 1].max()), meter, f_score(ann[:, 0], beats), f_score(ann[ann[:, 1] == 1, 0], downs),
                     old.get(name, "?")))

    print(f"{'集':<2}{'用例':<22}{'参考拍速':>8}{'输出':>8}{'判定':>5} {'旧方法':>5}{'每小节拍数(参考/输出)':>16}{'拍点F':>7}{'强拍F':>7}")
    for s, n, rb, b, v, rm, m, bf, df, o in rows:
        print(f"{s:<2}{n:<22}{rb:8.1f}{b:8.1f}{v:>5} {o:>5}{rm:>10}/{m:<6}{'✓' if rm == m else '✗'}{bf:7.2f}{df:7.2f}")
    for s in ("A", "B"):
        sel = [r for r in rows if r[0] == s]
        if sel:
            print(f"{s}：速度正确 {sum(r[4] == '✓' for r in sel)}/{len(sel)}（旧方法 {sum(r[9] == '✓' for r in sel)}）"
                  f"；每小节拍数正确 {sum(r[5] == r[6] for r in sel)}/{len(sel)}"
                  f"；拍点 F 平均 {np.mean([r[7] for r in sel]):.2f}；强拍 F 平均 {np.mean([r[8] for r in sel]):.2f}")


if __name__ == "__main__":
    main()
