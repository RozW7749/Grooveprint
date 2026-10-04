"""M2 评估（spike）：拿人工参考谱给不同转写方案打分。

用法：python spikes/m2_eval.py test.mp3 output/test/drums.wav 参考.mid
  参考 .mid 由 MuseScore 从 .mscz 导出（导出时会自动展开反复记号）。

流程：
  1. 生成若干种输入（原混音、鼓轨、二者按比例叠加），分别跑 ADTOF，激活值缓存为 .npy
  2. 把参考谱的时间轴对齐到录音（全局偏移 + 速度微调）
  3. 按 ±50ms 计算每种方案、每种鼓件的 F 值，并找出差异最大的小节
"""
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from adtof_pytorch import FRAME_RNN_THRESHOLDS, LABELS_5, PeakPicker, transcribe_to_midi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drumscribe.audio import load_audio  # noqa: E402

SR = 44100
TOL = 0.05
CLASSES = ["BD", "SD", "TT", "HH", "CY"]  # 与 ADTOF 输出顺序一致：35, 38, 47, 42, 49
# GM 音符号 → 五件套类别（ride 归入 CY，与 ADTOF 训练时的合并方式一致）
GM_TO_CLASS = {35: "BD", 36: "BD",
               37: "SD", 38: "SD", 40: "SD",
               41: "TT", 43: "TT", 45: "TT", 47: "TT", 48: "TT", 50: "TT",
               42: "HH", 44: "HH", 46: "HH",
               49: "CY", 51: "CY", 52: "CY", 53: "CY", 55: "CY", 57: "CY", 59: "CY"}


# ---------- 转写 ----------
def activations(wav_path, cache):
    if cache.exists():
        return np.load(cache)
    act = transcribe_to_midi(str(wav_path), "unused.mid", return_activations=True, device="cuda")[0]
    np.save(cache, act)
    return act


def pick(act):
    peaks = PeakPicker(thresholds=FRAME_RNN_THRESHOLDS, fps=100).pick(act, labels=LABELS_5)[0]
    return {c: np.array(peaks[lab]) for c, lab in zip(CLASSES, LABELS_5)}


# ---------- 参考谱 ----------
def load_reference(mid_path):
    m = pretty_midi.PrettyMIDI(str(mid_path))
    ref = {c: [] for c in CLASSES}
    unknown = set()
    for ins in m.instruments:
        for n in ins.notes:
            c = GM_TO_CLASS.get(n.pitch)
            if c:
                ref[c].append(n.start)
            else:
                unknown.add(n.pitch)
    if unknown:
        print(f"注意：参考谱中有未归类的音符号 {sorted(unknown)}，已忽略")
    return {c: np.unique(np.round(v, 4)) for c, v in ref.items()}, m.get_downbeats()


# ---------- 对齐与评分 ----------
def match(ref, est, tol=TOL):
    """贪心一一配对，返回 (命中数, 参考数, 估计数, 已配对的参考时间, 对应的估计时间)。"""
    used = np.zeros(len(est), bool)
    pairs = []
    for t in ref:
        if len(est) == 0:
            break
        d = np.abs(est - t)
        d[used] = np.inf
        j = int(d.argmin())
        if d[j] <= tol:
            used[j] = True
            pairs.append((t, est[j]))
    return len(pairs), len(ref), len(est), pairs


def f1(hit, n_ref, n_est):
    return 2 * hit / (n_ref + n_est) if n_ref + n_est else 1.0


def align(ref, est):
    """找 t_est ≈ a * t_ref + b，用底鼓+军鼓的命中数作为目标。"""
    anchor_ref = np.sort(np.concatenate([ref["BD"], ref["SD"]]))
    anchor_est = np.sort(np.concatenate([est["BD"], est["SD"]]))

    def score(a, b, tol=TOL):
        return match(a * anchor_ref + b, anchor_est, tol)[0]

    best = max(((score(1.0, b), b) for b in np.arange(-3, 3, 0.005)))
    b = best[1]
    best = max(((score(a, b + db, 0.03), a, b + db)
                for a in np.linspace(0.995, 1.005, 41) for db in np.arange(-0.03, 0.031, 0.005)))
    return best[1], best[2]


def transform(ref, a, b):
    return {c: a * v + b for c, v in ref.items()}


def report(name, ref, est):
    row, tot = [], [0, 0, 0]
    for c in CLASSES:
        h, nr, ne, _ = match(ref[c], est[c])
        row.append(f"{f1(h, nr, ne):6.2f}")
        tot = [tot[0] + h, tot[1] + nr, tot[2] + ne]
    print(f"  {name:<22}" + "".join(row) + f"{f1(*tot):8.2f}")


def bar_scores(ref, est, downbeats, classes):
    """逐小节计算指定鼓件的合并 F 值，用来定位出错区段。"""
    edges = np.append(downbeats, downbeats[-1] + np.diff(downbeats).mean())
    out = []
    for i in range(len(downbeats)):
        lo, hi = edges[i] - TOL, edges[i + 1] - TOL
        tot = [0, 0, 0]
        for c in classes:
            r = ref[c][(ref[c] >= lo) & (ref[c] < hi)]
            e = est[c][(est[c] >= lo) & (est[c] < hi)]
            h, nr, ne, _ = match(r, e)
            tot = [tot[0] + h, tot[1] + nr, tot[2] + ne]
        out.append((f1(*tot), tot))
    return out


def main(song_path, stem_path, ref_mid):
    work = Path(stem_path).parent / "m2"
    work.mkdir(parents=True, exist_ok=True)

    # 1. 准备输入：混音与鼓轨都经同一 ffmpeg 路径解码，保证二者逐采样对齐
    mix = load_audio(song_path, SR, 1)[0]
    stem = load_audio(stem_path, SR, 1)[0]
    n = min(len(mix), len(stem))
    mix, stem = mix[:n], stem[:n]
    variants = {"mix": mix, "stem": stem, "mix+1.0stem": mix + stem, "mix+2.0stem": mix + 2 * stem}
    acts = {}
    for name, sig in variants.items():
        wav = work / f"in_{name}.wav"
        if not wav.exists():
            sf.write(str(wav), sig / (np.abs(sig).max() * 1.05), SR, subtype="PCM_16")
        acts[name] = activations(wav, work / f"act_{name}.npy")
    # 激活值层面的融合：不改输入，直接合并两次推理的输出
    acts["fuse_max(mix,stem)"] = np.maximum(acts["mix"], acts["stem"])
    acts["fuse_mean(mix,stem)"] = (acts["mix"] + acts["stem"]) / 2
    ests = {k: pick(v) for k, v in acts.items()}

    # 2. 对齐参考谱
    ref_raw, ref_downbeats = load_reference(ref_mid)
    a, b = align(ref_raw, ests["mix"])
    ref = transform(ref_raw, a, b)
    downbeats = a * ref_downbeats + b
    print(f"\n对齐：t_录音 = {a:.4f} × t_谱 + {b:+.3f}s（等效录音速度 {115 / a:.2f} BPM）")
    _, _, _, pairs = match(np.sort(np.concatenate([ref["BD"], ref["SD"]])),
                           np.sort(np.concatenate([ests["mix"]["BD"], ests["mix"]["SD"]])))
    pairs = np.array(pairs)
    for lo in range(0, int(pairs[:, 0].max()) + 1, 60):
        sel = (pairs[:, 0] >= lo) & (pairs[:, 0] < lo + 60)
        if sel.any():
            res = (pairs[sel, 1] - pairs[sel, 0]) * 1000
            print(f"  {lo // 60}:{lo % 60:02d} 起 60 秒内残差：中位 {np.median(res):+.0f}ms，"
                  f"绝对值 90 分位 {np.percentile(np.abs(res), 90):.0f}ms")

    # 3. 评分
    print("\n参考谱各鼓件音符数：" + "  ".join(f"{c}={len(ref[c])}" for c in CLASSES))
    print(f"\n各方案 F 值（±{TOL * 1000:.0f}ms）")
    print(f"  {'方案':<20}" + "".join(f"{c:>6}" for c in CLASSES) + f"{'合计':>7}")
    for name, est in ests.items():
        report(name, ref, est)

    # 4. 逐小节定位：以 mix 和 stem 的底鼓差异为例（对应反馈中 2:50 附近的问题）
    bd_mix = bar_scores(ref, ests["mix"], downbeats, ["BD"])
    bd_stem = bar_scores(ref, ests["stem"], downbeats, ["BD"])
    print("\n底鼓逐小节 F 值差异最大的小节（stem − mix）：")
    diffs = sorted(range(len(downbeats)), key=lambda i: bd_mix[i][0] - bd_stem[i][0])[:12]
    for i in sorted(diffs):
        t = downbeats[i]
        clock = f"{int(t // 60)}:{t % 60:04.1f}" if t >= 0 else f"-{-t:.1f}s"  # 弱起小节可能早于音频开头
        print(f"  第 {i + 1:>3} 小节 {clock}  "
              f"mix {bd_mix[i][0]:.2f} (命中/参考/估计 {bd_mix[i][1]})  "
              f"stem {bd_stem[i][0]:.2f} ({bd_stem[i][1]})")

    np.savez(work / "eval_state.npz", a=a, b=b, downbeats=downbeats)


if __name__ == "__main__":
    main(*sys.argv[1:4])
