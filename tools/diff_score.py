"""输出谱与参考谱逐音比对，生成标色的 .mscz：红色 = 输出有、参考没有（多出或判错）；
蓝色 = 参考有、输出没有（漏掉的音，补进谱面显示）；黑色 = 一致。同时打印 V4 / V5 口径的统计。

用法：python tools/diff_score.py output/歌曲/drums.mid 参考谱.mid [-o 输出.mscz]
比对口径（PRD v0.6）：每个音按"底鼓 / 军鼓 / 踩镲 / ride / crash / 嗵鼓"区分，同一格（16 分）比较；
军鼓边击与鬼音、踩镲开闭与脚踩、嗵鼓高中低不在此区分（属 V5 细分音色，另行统计）。
实现：MIDI 无法携带颜色 → 合并后的 MIDI 经 MuseScore 转 MusicXML，逐音加 color 属性，再由 MuseScore 转 .mscz。
"""
import argparse
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import mido

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drumscribe.evaluate import best_offset  # noqa: E402
from drumscribe.kit import FAMILY_OF, GM_TO_SUB, gm_note  # noqa: E402

MUSESCORE = r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"
RED, BLUE = "#E02020", "#2060E0"
V4 = ("BD", "SD", "HH", "RIDE")


def key(sub):
    fam = FAMILY_OF[sub]
    if fam == "CY":
        return "RIDE" if sub in ("CY_ride", "CY_bell") else "CRASH"
    return fam


def notes_by_slot(path):
    """MIDI → {16 分格: {比对键: 音符号}}、ticks_per_beat，以及 {(16 分格, 音符号): 实际 tick}（连音音符不在 16 分格上）。"""
    mf = mido.MidiFile(str(path))
    out, ticks, t = defaultdict(dict), {}, 0
    for msg in mido.merge_tracks(mf.tracks):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.note in GM_TO_SUB:
            s = round(t * 4 / mf.ticks_per_beat)
            out[s][key(GM_TO_SUB[msg.note])] = msg.note
            ticks[(s, msg.note)] = t
    return out, mf.ticks_per_beat, ticks


def run_musescore(src, dst):
    subprocess.run([MUSESCORE, "-o", str(dst), str(src)], capture_output=True, timeout=300, check=False)
    if not Path(dst).exists():
        raise RuntimeError(f"MuseScore 转换失败：{src} → {dst}")


def xml_note_ticks(xml, tpb):
    """MusicXML 中每个 <note> 的 (起始 tick, MIDI 音符号)；休止、倚音为 None。"""
    inst = {m.group(1): int(m.group(2)) - 1 for m in
            re.finditer(r'<midi-instrument id="([^"]+)">.*?<midi-unpitched>(\d+)</midi-unpitched>', xml, re.S)}
    out, divisions, start = [], 1, 0
    for meas in re.finditer(r"<measure[ >].*?</measure>", xml, re.S):
        body = meas.group()
        d = re.search(r"<divisions>(\d+)</divisions>", body)
        if d:
            divisions = int(d.group(1))
        pos = last = longest = 0
        for el in re.finditer(r"<note( [^>]*)?>.*?</note>|<backup>.*?</backup>|<forward>.*?</forward>", body, re.S):
            s = el.group()
            dur = int(re.search(r"<duration>(\d+)</duration>", s).group(1)) if "<duration>" in s else 0
            if s.startswith("<backup"):
                pos -= dur
                continue
            if s.startswith("<forward"):
                pos += dur
                continue
            if "<grace" in s:
                out.append(None)
                continue
            at = last if "<chord/>" in s else pos
            if "<chord/>" not in s:
                last, pos = pos, pos + dur
            longest = max(longest, pos)
            if "<rest" in s:
                out.append(None)
                continue
            i = re.search(r'<instrument id="([^"]+)"', s)
            out.append((start + round(at * tpb / divisions), inst.get(i.group(1)) if i else None))
        start += round(longest * tpb / divisions)
    return out


def compare(est_path: Path, ref_path: Path) -> dict:
    """逐音比对输出谱与参考谱。返回 V4（按拍完全一致）与各鼓件 [一致, 多, 漏]，以及标色用的红 / 蓝音符。"""
    est, tpb, est_ticks = notes_by_slot(est_path)
    ref, _, _ = notes_by_slot(ref_path)
    off = best_offset({s: set(v) for s, v in ref.items()}, {s: set(v) for s, v in est.items()})
    ref = {s - off: v for s, v in ref.items()}                     # 换到输出谱的格号
    # 摇摆小节：输出按约定记为平直 8 分，参考谱（演奏 MIDI 或三连记法）的摇摆反拍在拍内 2/3，取整后落在第 4 个 16 分格
    # → 并回第 3 格（8 分反拍）再比对
    ana = est_path.with_name("analysis.json")
    swing = set()
    if ana.exists():
        import json
        a = json.loads(ana.read_text(encoding="utf-8"))
        if a.get("meter") != "6/8":
            spb0 = {"4/4": 16, "3/4": 12}.get(a.get("meter"), 16)
            swing = {b for x, z in a.get("swing_bars", []) for b in range(x - 1, z)}
    if swing:
        moved = defaultdict(dict)
        for s, v in ref.items():
            t = s - 1 if s // spb0 in swing and s % 4 == 3 else s
            moved[t].update(v)
        ref = dict(moved)
    red, blue = set(), {}                                          # (tick, 音符号)
    stats = defaultdict(lambda: [0, 0, 0])                         # 键 → [一致, 多, 漏]
    for s in set(est) | set(ref):
        e, r = est.get(s, {}), ref.get(s, {})
        for k in set(e) | set(r):
            if k in e and k in r:
                stats[k][0] += 1
            elif k in e:
                stats[k][1] += 1
                red.add((est_ticks.get((s, e[k]), s * tpb // 4), e[k]))
            else:
                stats[k][2] += 1
                sub = GM_TO_SUB[r[k]]
                blue[(s * tpb // 4, gm_note(FAMILY_OF[sub], sub))] = True

    # V4：按拍完全一致（底鼓 / 军鼓 / 踩镲 / ride），只统计参考谱有音符的小节
    mf = mido.MidiFile(str(est_path))
    sig = next(m for m in mido.merge_tracks(mf.tracks) if m.type == "time_signature")
    spb = sig.numerator * 16 // sig.denominator
    beat = 6 if sig.denominator == 8 else 4                       # 6/8 按附点四分音符分拍
    bars = sorted({s // spb for s in ref if s >= 0})
    ok = total = 0
    for b in bars:
        for k in range(spb // beat):
            total += 1
            ok += all({x for x in est.get(s, {}) if x in V4} == {x for x in ref.get(s, {}) if x in V4}
                      for s in range(b * spb + k * beat, b * spb + (k + 1) * beat))
    return {"off": off, "bars": len(bars), "v4_ok": ok, "v4_total": total, "stats": dict(stats),
            "red": red, "blue": blue, "tpb": tpb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("est", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("-o", type=Path)
    ap.add_argument("--no-mscz", action="store_true", help="只打印统计，不生成标色 .mscz")
    args = ap.parse_args()
    out_path = args.o or args.est.with_name("drums_diff.mscz")

    r = compare(args.est, args.ref)
    red, blue, tpb, stats = r["red"], r["blue"], r["tpb"], r["stats"]
    print(f"对齐偏移 {r['off']:+d} 格；参考谱 {r['bars']} 小节")
    print(f"V4（底鼓 / 军鼓 / 踩镲 / ride，按拍完全一致）：{r['v4_ok']}/{r['v4_total']} = {r['v4_ok'] / max(r['v4_total'], 1):.1%}")
    for k in ("BD", "SD", "HH", "RIDE", "CRASH", "TT"):
        a, m, l = stats.get(k, (0, 0, 0))
        f = 2 * a / max(2 * a + m + l, 1)
        print(f"  {k:<6} 一致 {a:>4}  多（红）{m:>4}  漏（蓝）{l:>4}  F {f:.3f}")
    if args.no_mscz:
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        merged = mido.MidiFile(str(args.est))
        abs_events, t = [], 0
        for msg in merged.tracks[0]:
            t += msg.time
            abs_events.append((t, 1, msg))
        for (tick, note) in blue:
            abs_events.append((tick, 2, mido.Message("note_on", channel=9, note=note, velocity=64)))
            abs_events.append((tick + tpb // 8, 0, mido.Message("note_off", channel=9, note=note, velocity=0)))
        end = [e for e in abs_events if e[2].type == "end_of_track"]
        abs_events = sorted([e for e in abs_events if e[2].type != "end_of_track"], key=lambda e: (e[0], e[1]))
        track, now = mido.MidiTrack(), 0
        for tick, _, msg in abs_events:
            track.append(msg.copy(time=tick - now))
            now = tick
        last = max([now] + [e[0] for e in end])
        track.append(mido.MetaMessage("end_of_track", time=last - now))
        merged.tracks = [track]
        merged.save(str(tmp / "merged.mid"))

        run_musescore(tmp / "merged.mid", tmp / "merged.musicxml")
        xml = (tmp / "merged.musicxml").read_text(encoding="utf-8")
        ticks = xml_note_ticks(xml, tpb)
        tags = list(re.finditer(r"<note( [^>]*)?>", xml))
        assert len(tags) == len(ticks), (len(tags), len(ticks))
        n_red = n_blue = 0
        for m, tn in sorted(zip(tags, ticks), key=lambda x: -x[0].start()):
            if tn is None:
                continue
            color = RED if tn in red else BLUE if tn in blue else None
            if color:
                xml = xml[:m.start()] + m.group()[:-1] + f' color="{color}">' + xml[m.end():]
                n_red += color == RED
                n_blue += color == BLUE
        # 去掉导出时带出的换行 / 换页记号，否则重新导入后变成固定分行分页（每页只排几小节）
        xml = re.sub(r' new-(system|page)="yes"', "", xml)
        (tmp / "colored.musicxml").write_text(xml, encoding="utf-8")
        run_musescore(tmp / "colored.musicxml", out_path)
    print(f"标色：红 {n_red}/{len(red)}，蓝 {n_blue}/{len(blue)} → {out_path}")


if __name__ == "__main__":
    main()
