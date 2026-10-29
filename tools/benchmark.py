"""模型对比评估：用指定参数跑完 test~test4 与测试套件（合成 A + MDB），按同一口径汇总。

用法：
  python tools/benchmark.py 名称 [--extra "--sep-model htdemucs_ft"] [--drums-from 名称] [--drumsep-from 名称]
  python tools/benchmark.py --table            # 汇总所有已跑方案，打印对比表
  --drums-from：复用另一方案的 drums.wav（分轨模型相同时省去分轨）；--drumsep-from：同时复用 drumsep.npy
  名称为 base 时，源可写 current：复用 output/ 下当前版本（testre4、test2re16、test3re15、test4re3、output/suite）

输出目录 output/bench/名称/；结果 tests/results/bench_名称.json。
口径：
  V4      tools/diff_score.compare：底鼓 / 军鼓 / 踩镲 / ride 按拍完全一致（test、test2、test4）
  F1      5 类大类、±50ms、逐音累加（run_suite 同口径）；"转写"= 量化前原始击点，"最终"= 输出 MIDI
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
from diff_score import compare  # noqa: E402
from run_suite import CLASSES, by_family, est_midi_events, f_from_counts, midi_events, onset_counts  # noqa: E402

PY = sys.executable
SONGS = {   # 歌名 → (音频, 参考谱, 参考谱时间偏移：数字 = 固定秒数，"bar" = 用输出的 bar_start，None = 无参考)
    "test": ("test.mp3", "tests/references/test_reference.mid", -0.505),
    "test2": ("test2.mp3", "tests/references/test2_reference.mid", "bar"),
    "test3": ("test3.mp3", None, None),
    "test4": ("test4.wav", "tests/references/test4_reference.mid", 0.0),
}
CURRENT = {"test": "output/testre4", "test2": "output/test2re16", "test3": "output/test3re15",
           "test4": "output/test4re3", "suite": "output/suite"}


def copy_stems(src_root, dst_root, drumsep):
    """把 drums.wav（以及可选的 drumsep.npy）从来源方案复制到本方案对应目录。"""
    names = ["drums.wav"] + (["drumsep.npy"] if drumsep else [])
    pairs = []
    for song in SONGS:
        src = Path(CURRENT[song]) if src_root == "current" else Path(src_root) / "songs" / song
        pairs.append((ROOT / src, dst_root / "songs" / song))
    suite_src = ROOT / (CURRENT["suite"] if src_root == "current" else Path(src_root) / "suite")
    for sub in ("A", "B"):
        if (suite_src / sub).exists():
            for d in (suite_src / sub).iterdir():
                pairs.append((d, dst_root / "suite" / sub / d.name))
    for src, dst in pairs:
        dst.mkdir(parents=True, exist_ok=True)
        for n in names:
            if (src / n).exists():
                shutil.copy2(src / n, dst / n)


def run_songs(root, extra):
    times = {}
    for song, (audio, _, _) in SONGS.items():
        t0 = time.time()
        cmd = [PY, "-W", "ignore", "-m", "drumscribe", audio, "-o", str(root / "songs"), "--reuse-stem"] + extra
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit(f"{song} 运行失败")
        out = root / "songs" / song
        # 输出目录以音频文件名命名（test4.wav → test4），统一到歌名
        times[song] = round(time.time() - t0, 1)
    return times


def score_song(root, song):
    _, ref, off = SONGS[song]
    d = root / "songs" / song
    ana = json.loads((d / "analysis.json").read_text(encoding="utf-8"))
    res = {"bpm": ana["bpm"], "meter": ana["meter"]}
    if ref is None:
        return res
    c = compare(d / "drums.mid", ROOT / ref)
    res["v4"] = round(c["v4_ok"] / max(c["v4_total"], 1), 4)
    truth = by_family(midi_events(ROOT / ref, ana["bar_start"] if off == "bar" else off))
    raw = {k: np.array(v) for k, v in json.loads((d / "hits_raw.json").read_text()).items()}
    final = by_family(est_midi_events(d / "drums.mid", ana))
    res["f_raw"] = round(f_from_counts(onset_counts(truth, raw)), 4)
    fc = onset_counts(truth, final)
    res["f_final"] = round(f_from_counts(fc), 4)
    res["f_class"] = {k: round(2 * v[0] / max(v[1] + v[2], 1), 3) for k, v in fc.items()}
    return res


def suite_summary(path):
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for s in ("A", "B"):
        rows = r.get(s, [])
        raw = {c: [sum(x["raw"][c][i] for x in rows) for i in range(3)] for c in CLASSES}
        fin = {c: [sum(x["final"][c][i] for x in rows) for i in range(3)] for c in CLASSES}
        out[s] = {"n": len(rows), "f_raw": round(f_from_counts(raw), 4), "f_final": round(f_from_counts(fin), 4),
                  "tempo_ok": sum(x["tempo"] == "✓" for x in rows), "meter_ok": sum(bool(x["meter_ok"]) for x in rows)}
        if s == "A":
            out[s]["v4_beat"] = round(float(np.mean([x["v4_beat"] for x in rows])), 4)
        else:
            out[s]["downbeat"] = round(float(np.mean([x["downbeat"] for x in rows if x["downbeat"] is not None])), 4)
    out["failures"] = len(r.get("failures", []))
    return out


def table():
    rows = []
    for p in sorted((ROOT / "tests" / "results").glob("bench_*.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    rows.sort(key=lambda r: r.get("time", ""))
    hdr = ["方案", "参数", "test V4", "test2 V4", "test4 V4", "test F1", "test2 F1", "test4 F1",
           "MDB 转写F1", "MDB 最终F1", "合成 最终F1", "合成 V4", "拍号 A/B", "单曲耗时(s)"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        s = r["songs"]
        g = lambda k, f: f"{s[k][f]:.1%}" if f in s.get(k, {}) else "-"
        h = lambda k, f: f"{s[k][f]:.3f}" if f in s.get(k, {}) else "-"
        a, b = r["suite"]["A"], r["suite"]["B"]
        print("| " + " | ".join([r["name"], r["extra"] or "（默认）", g("test", "v4"), g("test2", "v4"), g("test4", "v4"),
                                 h("test", "f_final"), h("test2", "f_final"), h("test4", "f_final"),
                                 f"{b['f_raw']:.3f}", f"{b['f_final']:.3f}", f"{a['f_final']:.3f}", f"{a['v4_beat']:.1%}",
                                 f"{a['meter_ok']}/{a['n']} · {b['meter_ok']}/{b['n']}",
                                 f"{np.mean(list(r['times'].values())):.0f}"]) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("--extra", default="")
    ap.add_argument("--drums-from", default=None)
    ap.add_argument("--drumsep-from", default=None)
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    if args.table:
        return table()
    root = ROOT / "output" / "bench" / args.name
    src = args.drumsep_from or args.drums_from
    if src:
        copy_stems(src if src == "current" else ROOT / "output" / "bench" / src, root, bool(args.drumsep_from))
    extra = args.extra.split()
    times = run_songs(root, extra)
    print("单曲耗时", times, flush=True)
    songs = {s: score_song(root, s) for s in SONGS}
    print(json.dumps(songs, ensure_ascii=False), flush=True)
    tag = f"bench_{args.name}"
    subprocess.run([PY, "-W", "ignore", "tests/run_suite.py", "--tag", tag, "--out", str(root / "suite"),
                    "--extra", args.extra], cwd=ROOT, check=True, capture_output=True)
    latest = max((ROOT / "tests" / "results").glob(f"*_{tag}.json"), key=lambda p: p.stat().st_mtime)
    res = {"name": args.name, "extra": args.extra, "time": time.strftime("%Y-%m-%d %H:%M"), "times": times,
           "songs": songs, "suite": suite_summary(latest)}
    (ROOT / "tests" / "results" / f"bench_{args.name}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    table()


if __name__ == "__main__":
    main()
