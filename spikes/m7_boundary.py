"""M7 试验（spike）：用 DrumSep 踩镲轨修正"踩镲 / 吊镲类"边界——最终输出中被标为吊镲类的音符，
若 踩镲轨能量 / (ride 轨 + crash 轨能量) ≥ τ，改回踩镲。在测试套件输出上按不同 τ 统计改对、改错的数量。

用法：python spikes/m7_boundary.py   （需先跑过 tests/run_suite.py，复用其 drums.mid、analysis.json、drumsep.npy）
参考：MDB 用细类标注；test 用人工参考谱；test2re4 无参考，用户确认全曲没有 ride（标为吊镲类的应几乎都是踩镲）。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from drumscribe.drumsep import STEMS  # noqa: E402
from drumscribe.evaluate import gm_events_to_subs  # noqa: E402
from drumscribe.kit import FAMILY_OF  # noqa: E402
from run_suite import MDB, MDB_SUB, midi_events  # noqa: E402

SR = 44100
TAUS = (5, 8, 10, 12, 15, 20, 30)


def ratio(stems, t):
    def e(k):
        x = stems[k][max(int((t - 0.02) * SR), 0):int((t + 0.06) * SR)]
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    return e("hh") / (e("ride") + e("crash") + 1e-9)


def cy_notes(song_dir):
    ana = json.loads((song_dir / "analysis.json").read_text(encoding="utf-8"))
    ev = gm_events_to_subs(midi_events(song_dir / "drums.mid", ana["bar_start"]))
    stems = {k: v.astype(np.float32).mean(0) for k, v in zip(STEMS, np.load(song_dir / "drumsep.npy"))}
    return [(t, ratio(stems, t)) for t, s in ev if FAMILY_OF[s] == "CY"]


def truth_family(ref, t, tol=0.05):
    """参考中 t 附近（±tol）有踩镲 → HH；有吊镲类 → CY；都有取最近；都没有 → None（本就是多出的音）。"""
    near = [(abs(rt - t), FAMILY_OF[s]) for rt, s in ref if abs(rt - t) <= tol and FAMILY_OF[s] in ("HH", "CY")]
    return min(near)[1] if near else None


def main():
    sets = []
    for wav in sorted((MDB / "audio" / "full_mix").glob("*_MIX.wav")):
        name = wav.stem.replace("_MIX", "")
        ref = []
        for line in (MDB / "annotations" / "subclass" / f"{name}_subclass.txt").read_text().split("\n"):
            p = line.split()
            if len(p) == 2 and p[1] in MDB_SUB:
                ref.append((float(p[0]), MDB_SUB[p[1]]))
        sets.append(("MDB", ROOT / "output" / "suite" / "B" / wav.stem, ref))
    sets.append(("test", ROOT / "output" / "regress" / "test",
                 gm_events_to_subs(midi_events(ROOT / "output" / "test" / "m2" / "reference.mid", -0.505))))
    sets.append(("test2re4", ROOT / "output" / "test2re4", None))

    stats = {}
    for label, d, ref in sets:
        if not (d / "drumsep.npy").exists():
            continue
        for t, r in cy_notes(d):
            truth = "HH" if ref is None else truth_family(ref, t)
            for tau in TAUS:
                k = (label, tau)
                s = stats.setdefault(k, {"HH改对": 0, "HH未改": 0, "CY误改": 0, "CY保留": 0, "多余": 0})
                if truth == "HH":
                    s["HH改对" if r >= tau else "HH未改"] += 1
                elif truth == "CY":
                    s["CY误改" if r >= tau else "CY保留"] += 1
                else:
                    s["多余"] += 1
    for label in ("MDB", "test", "test2re4"):
        print(f"\n[{label}] 输出中标为吊镲类的音符：参考为踩镲的改回了多少 / 参考为吊镲类的被误改了多少")
        for tau in TAUS:
            s = stats.get((label, tau))
            if s:
                hh, cy = s["HH改对"] + s["HH未改"], s["CY误改"] + s["CY保留"]
                print(f"  τ={tau:>3}: 踩镲改回 {s['HH改对']}/{hh}" + (f" ({s['HH改对'] / hh:.0%})" if hh else "")
                      + f"   吊镲误改 {s['CY误改']}/{cy}" + (f" ({s['CY误改'] / cy:.0%})" if cy else ""))


if __name__ == "__main__":
    main()
