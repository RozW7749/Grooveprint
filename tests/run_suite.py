"""测试套件：对合成测试集 A 与 MDB Drums 真实录音集 B 运行完整流程并打分。

用法：python tests/run_suite.py [--suite A|B|all] [--only 名称片段] [--no-post] [--tag 标签]

两层击点 F（按音频时间 ±50ms 比对）：
  转写 F：量化前的原始击点（hits_raw.json），只反映转写模型本身，不受测速/量化/后处理影响
  最终 F：最终 MIDI 换算回音频时间，反映整条流程（测速错时会被量化拖累）
A（data/synth，tests/make_synth.py 生成，参考为精确 MIDI 与演奏版真实发声时间）：
  另评速度、拍号、强拍（小节线与参考对齐），以及按网格的 V4（按拍 / 按小节）
B（data/mdb，MDB Drums 23 首，CC BY-NC-SA 4.0，参考为专家标注）：
  另评速度（标注拍点线性拟合）、拍号、强拍命中率（标注强拍 ±70ms 内有小节线）
F 的汇总按"所有曲目的命中数/参考数/输出数累加后再算"，避免某曲目某类参考为 0 时 F=0 拉低平均。
结果打印成表，并存为 tests/results/<时间>_<标签>.json，便于不同版本之间比较。
"""
import argparse
import json
import subprocess
from collections import defaultdict
import sys
import time
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drumscribe.evaluate import (CLASSES, GM_TO_CLASS, SUB_FAMILIES, beat_slots, compare,  # noqa: E402
                                 gm_events_to_subs, load_slots, match_onsets, sub_confusion)

OUT = ROOT / "output" / "suite"
EXTRA = []                 # 传给 drumscribe 的额外参数（--extra，用于模型对比）
MDB = ROOT / "data" / "mdb"
MDB_CLASS = {"KD": "BD", "SD": "SD", "HH": "HH", "TT": "TT", "CY": "CY"}   # OT（其他）不计
# MDB 细类 → 细分类别（中国镲、溅镲并入 crash；铃鼓 TMB 等不计）
MDB_SUB = {"KD": "BD", "SD": "SD", "SDB": "SD", "SDD": "SD", "SDF": "SD", "SDG": "SD", "SDNS": "SD", "SST": "SD_rim",
           "CHH": "HH_closed", "PHH": "HH_pedal", "OHH": "HH_open",
           "RDC": "CY_ride", "RDB": "CY_bell", "CRC": "CY_crash", "CHC": "CY_crash", "SPC": "CY_crash",
           "HIT": "TT_high", "MHT": "TT_mid", "HFT": "TT_floor", "LFT": "TT_floor"}


# ---------------- 公共 ----------------
def run_pipeline(audio, out_dir, no_post):
    cmd = [sys.executable, "-m", "drumscribe", str(audio), "-o", str(out_dir), "--reuse-stem"] + EXTRA
    if no_post:
        cmd.append("--no-post")
    subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True)
    song = out_dir / Path(audio).stem
    read = lambda name: json.loads((song / name).read_text(encoding="utf-8"))
    raw = {c: np.array(v) for c, v in read("hits_raw.json").items()}
    return song / "drums.mid", read("analysis.json"), raw


def est_midi_events(mid, ana):
    """输出 MIDI 的鼓音符音频时间。摇摆小节中按平直记谱的反拍 8 分，按演奏换算回拍内 2/3 处（M8）。"""
    swing = {b for a, z in ana.get("swing_bars", []) for b in range(a - 1, z)}
    if not swing:
        return midi_events(mid, ana["bar_start"])
    mf = mido.MidiFile(str(mid))
    tpb = mf.ticks_per_beat
    bar_ticks = None
    tempo_map, notes, tick = [], [], 0
    for msg in mido.merge_tracks(mf.tracks):
        tick += msg.time
        if msg.type == "time_signature":
            bar_ticks = msg.numerator * tpb * 4 // msg.denominator
        elif msg.type == "set_tempo":
            tempo_map.append((tick, msg.tempo))
        elif msg.type == "note_on" and msg.velocity > 0 and msg.channel == 9:
            t = tick
            if t // bar_ticks in swing and t % tpb == tpb // 2:
                t += tpb // 6
            notes.append((t, msg.note))

    def seconds(t):
        sec, last, tempo = 0.0, 0, 500000
        for k, tp in tempo_map:
            if k > t:
                break
            sec += mido.tick2second(k - last, tpb, tempo)
            last, tempo = k, tp
        return sec + mido.tick2second(t - last, tpb, tempo)
    return [(ana["bar_start"] + seconds(t), n) for t, n in notes]


def midi_events(mid, offset=0.0):
    """MIDI 中鼓音符（channel 10）的 [(音频时间秒, GM 音符号)]：t = offset + MIDI 内按速度表换算的秒数。"""
    out, t = [], 0.0
    for msg in mido.MidiFile(str(mid)):          # 直接遍历 MidiFile 时 msg.time 为按速度表换算的秒数
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.channel == 9:
            out.append((offset + t, msg.note))
    return out


def by_family(events):
    """[(秒, GM)] → {大类: 排序后的时间数组}。"""
    out = {c: [] for c in CLASSES}
    for t, n in events:
        if n in GM_TO_CLASS:
            out[GM_TO_CLASS[n]].append(t)
    return {c: np.sort(v) for c, v in out.items()}


def midi_bar_times(mid, ana):
    """最终 MIDI 每条小节线对应的音频时间（按 MIDI 的拍号与速度表，含变速）。"""
    mf = mido.MidiFile(str(mid))
    tempos, numer, denom, end = [(0, 500000)], 4, 4, 0
    for tr in mf.tracks:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo))
            elif msg.type == "time_signature" and tick == 0:
                numer, denom = msg.numerator, msg.denominator
        end = max(end, tick)
    tempos = sorted(dict(tempos).items())
    bar_ticks = mf.ticks_per_beat * 4 * numer // denom
    out = []
    for target in range(0, end + bar_ticks, bar_ticks):
        sec, last_tick, last_tempo = 0.0, 0, tempos[0][1]
        for tk, tp in tempos:
            if tk >= target:
                break
            sec += mido.tick2second(tk - last_tick, mf.ticks_per_beat, last_tempo)
            last_tick, last_tempo = tk, tp
        out.append(ana["bar_start"] + sec + mido.tick2second(target - last_tick, mf.ticks_per_beat, last_tempo))
    return np.array(out)


def onset_counts(ref, est):
    """逐类 [命中, 参考数, 输出数]。"""
    return {c: [match_onsets(np.sort(ref[c]), np.sort(est[c])), len(ref[c]), len(est[c])] for c in CLASSES}


def f_from_counts(counts, classes=CLASSES):
    hit = sum(counts[c][0] for c in classes)
    n = sum(counts[c][1] + counts[c][2] for c in classes)
    return 2 * hit / n if n else None


def tempo_verdict(est, ref):
    r = est / ref
    for label, target, tol in (("✓", 1, 0.02), ("×2", 2, 0.04), ("×½", 0.5, 0.01), ("×1.5", 1.5, 0.03), ("×⅔", 2 / 3, 0.015)):
        if abs(r - target) <= tol:
            return label
    return "✗"


# ---------------- A：合成 ----------------
def eval_synth(case_dir, no_post):
    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    mid, ana, raw = run_pipeline(case_dir / f"{meta['name']}.mp3", OUT / "A", no_post)
    # 演奏版 MIDI 的时间即音频时间（make_synth 已把开头留白计入）
    truth_events = midi_events(case_dir / "performance.mid")
    est_events = est_midi_events(mid, ana)
    truth = by_family(truth_events)
    ref, spb, _, meter = load_slots(case_dir / "reference.mid")
    if meta.get("swing"):       # 参考谱把摇摆反拍记在拍内 2/3（三连记法，按 16 分取整为第 4 格）；本工具约定记为平直 8 分 + Swing 标记
        ref = {(s - 1 if s % 4 == 3 else s): c for s, c in ref.items()}
    res = compare(ref, load_slots(mid)[0], spb, beat_unit=beat_slots(meter))
    verdict = tempo_verdict(ana["bpm"], meta["tempo"][0][1]) if len(meta["tempo"]) == 1 else "变速"
    meter_ok = meter == ana["meter"]
    return {
        "name": meta["name"], "tempo_ref": "/".join(str(t) for _, t in meta["tempo"]), "tempo_est": ana["bpm"],
        "tempo": verdict, "meter_ref": meter, "meter_est": ana["meter"], "meter_ok": meter_ok,
        "downbeat": verdict == "✓" and meter_ok and res["offset"] % spb == 0,   # 速度或拍号错时强拍无从谈起
        "raw": onset_counts(truth, raw), "final": onset_counts(truth, by_family(est_events)),
        "sub": sub_conf(gm_events_to_subs(truth_events), gm_events_to_subs(est_events)),
        "v4_beat": round(res["v4_beat"]["rate"], 3), "v4_bar": round(res["v4"]["rate"], 3),
    }


def sub_conf(ref, est):
    """细分混淆计数，键转成字符串以便存 JSON：{大类: {"参考>输出": 次数}}。"""
    return {fam: {f"{r}>{e}": n for (r, e), n in conf.items()} for fam, conf in sub_confusion(ref, est).items()}


# ---------------- B：MDB 真实录音 ----------------
def eval_mdb(name, no_post):
    mid, ana, raw = run_pipeline(MDB / "audio" / "full_mix" / f"{name}_MIX.wav", OUT / "B", no_post)
    est_events = est_midi_events(mid, ana)
    ref = {c: [] for c in CLASSES}
    for line in (MDB / "annotations" / "class" / f"{name}_class.txt").read_text().split("\n"):
        parts = line.split()
        if len(parts) == 2 and parts[1] in MDB_CLASS:
            ref[MDB_CLASS[parts[1]]].append(float(parts[0]))
    ref_subs = []
    for line in (MDB / "annotations" / "subclass" / f"{name}_subclass.txt").read_text().split("\n"):
        parts = line.split()
        if len(parts) == 2 and parts[1] in MDB_SUB:
            ref_subs.append((float(parts[0]), MDB_SUB[parts[1]]))

    beats = np.array([[float(x) for x in ln.split()] for ln in
                      (MDB / "annotations" / "beats" / f"{name}_MIX.beats").read_text().split("\n") if ln.strip()])
    # 标注精度 10ms，中位间隔会有偏差；用拍点序号对时间做线性拟合求速度
    ref_bpm = 60 / np.polyfit(np.arange(len(beats)), beats[:, 0], 1)[0]
    ref_meter = f"{int(beats[:, 1].max())}/4"
    downbeats = beats[beats[:, 1] == 1, 0]
    lines = midi_bar_times(mid, ana)
    db_hit = (float(np.mean([np.min(np.abs(lines - d)) <= 0.07 for d in downbeats]))
              if len(downbeats) else None)
    return {
        "name": name, "tempo_ref": round(float(ref_bpm), 2), "tempo_est": ana["bpm"],
        "tempo": tempo_verdict(ana["bpm"], ref_bpm), "meter_ref": ref_meter, "meter_est": ana["meter"],
        "meter_ok": ref_meter == ana["meter"], "downbeat": db_hit,
        "raw": onset_counts(ref, raw), "final": onset_counts(ref, by_family(est_events)),
        "sub": sub_conf(ref_subs, gm_events_to_subs(est_events)),
    }


# ---------------- 汇总 ----------------
def fmt(v, pct=False):
    if v is None:
        return "   -"
    return f"{v:4.0%}" if pct else f"{v:4.2f}"


def per_class_f(counts):
    """单个用例的逐类 F：参考与输出都为 0 时记为 -。"""
    return [None if counts[c][1] + counts[c][2] == 0 else f_from_counts(counts, (c,)) for c in CLASSES]


def print_table(suite, rows):
    print(f"\n==== 测试集 {suite} ====")
    head = "用例" if suite == "A" else "曲目"
    tail = "  最终F  V4拍 V4小节" if suite == "A" else "  最终F"
    print(f"{head:<20}{'速度 参考/输出':>17} {'拍号':>9} {'强拍':>4} | 转写F  BD   SD   TT   HH   CY  合计 |{tail}")
    for r in rows:
        db = ("✓" if r["downbeat"] else "✗") if suite == "A" else fmt(r["downbeat"], pct=True)
        line = (f"{r['name'].replace('MusicDelta_', ''):<20}{r['tempo_ref']:>9}/{r['tempo_est']:<6.1f}{r['tempo']:<3}"
                f"{r['meter_ref']:>4}/{r['meter_est']:<3}{'✓' if r['meter_ok'] else '✗'} {db:>4} |      "
                + " ".join(fmt(v) for v in per_class_f(r["raw"])) + f" {fmt(f_from_counts(r['raw']))} | "
                + f"{fmt(f_from_counts(r['final']))}")
        if suite == "A":
            line += f"  {r['v4_beat']:4.0%}  {r['v4_bar']:4.0%}"
        print(line)

    n = len(rows)
    agg = lambda key: {c: [sum(r[key][c][i] for r in rows) for i in range(3)] for c in CLASSES}
    raw, final = agg("raw"), agg("final")
    tempo = {v: sum(r["tempo"] == v for r in rows) for v in dict.fromkeys(r["tempo"] for r in rows)}
    print(f"汇总（{n} 个）：速度 " + "  ".join(f"{k} {v}" for k, v in tempo.items())
          + f"；拍号正确 {sum(r['meter_ok'] for r in rows)}/{n}；"
          + (f"强拍正确 {sum(r['downbeat'] for r in rows)}/{n}" if suite == "A" else
             f"强拍命中率平均 {np.mean([r['downbeat'] for r in rows if r['downbeat'] is not None]):.0%}"))
    print("  转写 F（累加）：" + "  ".join(f"{c} {f_from_counts(raw, (c,)):.2f}" for c in CLASSES)
          + f"  合计 {f_from_counts(raw):.2f}")
    print("  最终 F（累加）：" + "  ".join(f"{c} {f_from_counts(final, (c,)):.2f}" for c in CLASSES)
          + f"  合计 {f_from_counts(final):.2f}")
    if suite == "A":
        print(f"  V4 平均：按拍 {np.mean([r['v4_beat'] for r in rows]):.0%}，按小节 {np.mean([r['v4_bar'] for r in rows]):.0%}")
    print_sub_summary(rows)


def print_sub_summary(rows):
    """细分类别：大类已对上的击点里，细分类别判对的比例，以及每种参考细类被输出成了什么。"""
    for fam in SUB_FAMILIES:
        conf = defaultdict(int)
        for r in rows:
            for key, n in r.get("sub", {}).get(fam, {}).items():
                conf[tuple(key.split(">"))] += n
        total = sum(conf.values())
        if not total:
            continue
        right = sum(n for (a, b), n in conf.items() if a == b)
        parts = []
        for ref_sub in sorted({a for a, _ in conf}):
            outs = {b: n for (a, b), n in conf.items() if a == ref_sub}
            parts.append(f"{ref_sub}({sum(outs.values())})→" + "/".join(f"{b} {n}" for b, n in
                                                                          sorted(outs.items(), key=lambda x: -x[1])))
        print(f"  细分 {fam}：正确 {right}/{total} = {right / total:.0%}；" + "；".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["A", "B", "all"])
    ap.add_argument("--only", default="")
    ap.add_argument("--no-post", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=None, help="输出根目录（默认 output/suite）")
    ap.add_argument("--extra", default="", help="传给 drumscribe 的额外参数，如 \"--sep-model htdemucs_ft\"")
    args = ap.parse_args()
    global OUT, EXTRA
    if args.out:
        OUT = args.out
    EXTRA = args.extra.split()

    results, failures = {}, []
    t0 = time.time()
    if args.suite in ("A", "all"):
        cases = sorted(p for p in (ROOT / "data" / "synth").iterdir() if p.is_dir() and args.only in p.name)
        results["A"] = []
        for c in cases:
            print(f"A: {c.name} ……", flush=True)
            try:
                results["A"].append(eval_synth(c, args.no_post))
            except subprocess.CalledProcessError as e:
                failures.append((c.name, e.stderr.decode(errors="ignore").strip().splitlines()[-1]))
    if args.suite in ("B", "all"):
        names = sorted(p.stem.replace("_MIX", "") for p in (MDB / "audio" / "full_mix").glob("*_MIX.wav")
                       if args.only in p.stem)
        results["B"] = []
        for n in names:
            print(f"B: {n} ……", flush=True)
            try:
                results["B"].append(eval_mdb(n, args.no_post))
            except subprocess.CalledProcessError as e:
                failures.append((n, e.stderr.decode(errors="ignore").strip().splitlines()[-1]))
    for suite, rows in results.items():
        if rows:
            print_table(suite, rows)
    if failures:
        print(f"\n！！ {len(failures)} 个用例运行失败（流程崩溃）：")
        for name, err in failures:
            print(f"  {name}: {err}")
    results["failures"] = failures

    out = ROOT / "tests" / "results"
    out.mkdir(parents=True, exist_ok=True)
    tag = (args.tag or "run") + ("_nopost" if args.no_post else "")
    path = out / f"{time.strftime('%Y%m%d_%H%M')}_{tag}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=lambda o: o.item()),
                    encoding="utf-8")   # default：numpy 标量（如 np.bool_）转成 Python 原生类型
    print(f"\n用时 {time.time() - t0:.0f} 秒；结果已存：{path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
