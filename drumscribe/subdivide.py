"""细分（M7）：用 DrumSep 6 轨给已识别的音符贴细分类别。大类仍以 ADTOF 为准（旁路设计）。

已启用：
- 吊镲类 ride / crash：比较击点新增的 ride 轨与 crash 轨能量（spikes/m7_drumsep.py：合成 83%、MDB 80%、test 87%，
  接入前全记为 crash，14~20%）。不用 DrumSep 判"踩镲还是吊镲"：ride 的声音大量漏进踩镲轨（ride 击点处踩镲轨能量
  占比 0.22，ride 轨仅 0.06），镲帽几乎全在踩镲轨。
- 踩镲 / 吊镲类边界（歌内单类判别，spikes/m7_oneclass.py）：ADTOF 常把开镲判成吊镲类（test2 开镲 316 个中 117 个）。
  每首歌用"明确的踩镲"作样本描出本曲踩镲的音色范围，范围内的吊镲类音符改回开镲；crash 典型角色（小节第一拍
  且与底鼓同格）不动。三类（踩镲 / ride / crash）正确率：test2 66%→87%，test 98%→98%，MDB 90.2%→90.5%（无一首变差）。
- 踩镲开 / 闭：余音比 + 开镲段落 / 重音开镲（见 _hh_open）
- 嗵鼓高 / 中 / 落地：曲内相对音高分组（见 _tom_pitch）
待开发：脚踩踩镲（见 log.md）。
"""
import logging

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .drumsep import STEMS
from .grid import Grid
from .score import Note

log = logging.getLogger(__name__)

SR = 44100
POST = (-0.02, 0.05)            # 击点后窗口（秒，相对格点时间）：量化后的格点时间与真实击点相差多在 ±15ms 内
PRE = (-0.07, -0.025)           # 击点前窗口：前一击的余音


def _power(sig, a, b):
    seg = sig[max(int(a * SR), 0):max(int(b * SR), 0)]
    return float(np.mean(seg ** 2)) if len(seg) else 0.0


def _ride_crash_margin(mono, t, downbeat):
    """log(ride/crash)（振幅尺度）：>0 偏 ride。只比较击点带来的新增能量（击点后减击点前）：
    前一记 crash 的余音长且响，比较总能量时其后约一小节的 ride 都会被判成 crash（test3 第 58 小节，用户指出）。
    新增量相对总量可忽略时比值趋于 0，交给上下文规则；比值上限约 ±1.96。
    例外：小节第一拍上新增能量主要落在踩镲轨时改用总能量——DrumSep 常把 crash 分进踩镲轨，
    此时 ride/crash 两轨新增为 0，会被上下文判成 ride（test3 第 124 小节第 1 拍，用户指出）。
    ride/crash 正确率（spikes/m7_ridecrash.py）：合成 96.4→99.3%，MDB 90.9→93.3%，test 96.2→96.2%。"""
    post = {k: _power(mono[k], t + POST[0], t + POST[1]) for k in ("hh", "ride", "crash")}
    pre = {k: _power(mono[k], t + PRE[0], t + PRE[1]) for k in ("hh", "ride", "crash")}
    inc = {k: max(post[k] - pre[k], 0.0) for k in post}
    if downbeat and inc["ride"] + inc["crash"] < 0.5 * sum(inc.values()):
        return 0.5 * float(np.log((post["ride"] + 1e-18) / (post["crash"] + 1e-18)))
    eps = 0.02 * (post["ride"] + post["crash"]) + 1e-18
    return 0.5 * float(np.log((inc["ride"] + eps) / (inc["crash"] + eps)))


def subdivide(notes: list[Note], grid: Grid, stems: dict, no_ride: bool = False) -> list[Note]:
    """no_ride：用户确认本曲没有 ride 时，判为 ride 的计时镲片一律改记为开镲（踩镲大类）。
    test2 的半开踩镲计时，ADTOF、DrumSep 踩镲轨能量比、高频平坦度都把它当成吊镲类（音色接近 ride），
    仅凭音频无法可靠区分，故交给用户这一首歌级的判断。"""
    # 只取用到的镲片三轨与嗵鼓轨；缓存为 float16，先转 float32 再求和（float16 直接求平均很慢：test3 2.5 秒 → 约 0.1 秒）
    mono = {k: (0.5 * (v[0].astype(np.float32) + v[1].astype(np.float32)) if v.ndim == 2 else v.astype(np.float32))
            for k, v in stems.items() if k in ("hh", "ride", "crash", "toms")}
    cy = [n for n in notes if n.cls == "CY"]
    margin = {}                                   # log(ride 能量 / crash 能量)：>0 偏 ride
    for n in cy:
        margin[id(n)] = _ride_crash_margin(mono, grid.slot_time(n.slot), n.slot % grid.slots_per_bar == 0)
        n.sub = "CY_ride" if margin[id(n)] > 0 else "CY_crash"
    _ride_crash_context(cy, margin, grid.slots_per_bar)
    notes = _hh_boundary(notes, grid, mono)
    sections = _hh_open(notes, grid, mono)
    notes = _open_section_cymbals(notes, grid, mono, sections)
    cy = [n for n in notes if n.cls == "CY"]
    _tom_pitch(notes, grid, mono["toms"])
    counts = {s: sum(n.sub == s for n in cy) for s in ("CY_ride", "CY_crash")}
    log.info(f"  细分 吊镲类：ride {counts['CY_ride']}，crash {counts['CY_crash']}")
    if no_ride:
        for n in cy:
            if n.sub == "CY_ride":
                n.cls, n.sub = "HH", "HH_open"
        log.info(f"  --no-ride：{counts['CY_ride']} 个 ride 改记为开镲")
    return notes


DENSE_PER_BAR = 3        # 前后 1 小节内平均每小节 ≥3 个吊镲类音符 → 计时（多为 ride）
STRONG_CRASH = 1.0       # log(ride/crash) < -1（crash 轨能量是 ride 轨的 e 倍以上）视为"明显像 crash"
ACCENT_CRASH = 1.6       # 计时段中 log(ride/crash) < -1.6 → crash 加花（不限小节第一拍）


def _ride_crash_context(cy, margin, spb):
    """按演奏习惯修正 ride / crash（用户反馈 test3re2：第 37~60 小节整段 ride 计时多被能量判为 crash，
    第 2、18 小节的 crash 被判为 ride）：
    - 密集（计时）：前后 1 小节内平均每小节 ≥ DENSE_PER_BAR 个 → ride；
      但小节第一拍上明显像 crash 的保留 crash（计时段开头的重音）
    - 稀疏：落在小节第一拍、或明显像 crash → crash；其余按能量
    - 计时段中的 crash 加花（test3 第 124 小节起 ride 节奏型里换 crash，用户指出）：新增能量非常像 crash
      （< -ACCENT_CRASH）时不论位置都判 crash
    注意：用 crash 计时的打法（摇滚副歌常见）会被判为 ride，需在测试套件上衡量得失。
    """
    slots = np.array([n.slot for n in cy])
    for n in cy:
        near = np.sum(np.abs(slots - n.slot) <= spb)              # 含自身，跨约 3 小节
        dense = near / 3 >= DENSE_PER_BAR
        downbeat = n.slot % spb == 0
        strong_crash = margin[id(n)] < -STRONG_CRASH
        if dense:
            accent = margin[id(n)] < -ACCENT_CRASH
            n.sub = "CY_crash" if (downbeat and strong_crash) or accent else "CY_ride"
        elif downbeat or strong_crash:
            n.sub = "CY_crash"


N_FFT = 2048
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
EDGES = np.geomspace(2000, 16000, 13)     # 2~16kHz 分 12 个对数频带
SEED_HH_SHARE = 0.8      # 踩镲样本：当前为踩镲，且踩镲轨占镲片三轨能量 ≥ 80%
MIN_SEEDS = 30           # 样本太少则不做（短曲、几乎不用踩镲的曲子）
SEED_PCT = 95            # 边界 = 样本自身距离（五折交叉）的 95% 分位


def _timbre(cym, mono, t, t_next):
    """音色特征：镲片三轨之和的高频频谱形状（12 带对数能量减均值）、余音比、三轨能量占比。"""
    i = int((t + 0.005) * SR)
    seg = cym[i:i + N_FFT]
    if len(seg) < N_FFT:
        return None
    p = np.abs(np.fft.rfft(seg * np.hanning(N_FFT))) ** 2
    bands = np.log([p[(FREQS >= a) & (FREQS < b)].sum() + 1e-12 for a, b in zip(EDGES[:-1], EDGES[1:])])

    def rms(x, a, b):
        s = x[max(int(a * SR), 0):max(int(b * SR), 0)]
        return float(np.sqrt(np.mean(s ** 2))) if len(s) else 0.0
    att = rms(cym, t - 0.005, t + 0.04) + 1e-9
    end = min(t + 0.19, t_next - 0.01)
    decay = rms(cym, t + 0.04, end) / att if end - (t + 0.04) >= 0.03 else 0.5
    e = [rms(mono[k], t - 0.005, t + 0.06) for k in ("hh", "ride", "crash")]
    tot = sum(e) + 1e-9
    return np.concatenate([bands - bands.mean(), [np.log(decay + 1e-3)], np.array(e) / tot])


def _hh_boundary(notes, grid, mono):
    """吊镲类 → 开镲：音色落在本曲踩镲范围内（Ledoit-Wolf 协方差的马氏距离）、且不是 crash 角色。
    crash 角色不看 crash 轨占比：test2 中 DrumSep 把多数真 crash 的能量分到了踩镲轨。
    改回的记为开镲：test2 中改回的 87 个踩镲有 85 个是开镲（有余音才会被当成吊镲）。"""
    spb = grid.slots_per_bar
    by_slot = {}
    for n in notes:
        by_slot.setdefault(n.slot, []).append(n)
    slots = sorted(s for s, ns in by_slot.items() if any(n.cls in ("HH", "CY") for n in ns))
    cym = mono["hh"] + mono["ride"] + mono["crash"]
    feats, kinds = [], []                  # kinds：每个有效格的 (是否样本, 可改的吊镲类音符或 None)
    for k, s in enumerate(slots):
        t = grid.slot_time(s)
        t_next = grid.slot_time(slots[k + 1]) if k + 1 < len(slots) else t + 1
        f = _timbre(cym, mono, t, t_next)
        if f is None:
            continue
        cls = {n.cls for n in by_slot[s]}
        cy = next((n for n in by_slot[s] if n.cls == "CY"), None)
        crash_role = s % spb == 0 and "BD" in cls
        feats.append(f)
        kinds.append(("CY" not in cls and f[-3] >= SEED_HH_SHARE,
                      cy if cy and "HH" not in cls and not crash_role else None))
    seeds = np.array([i for i, (seed, _) in enumerate(kinds) if seed])
    if len(seeds) < MIN_SEEDS:
        log.info(f"  细分 踩镲/吊镲边界：踩镲样本 {len(seeds)} 个，不足 {MIN_SEEDS}，跳过")
        return notes
    X = StandardScaler().fit_transform(np.array(feats))
    cv_d = np.empty(len(seeds))            # 五折交叉：样本不参与给自己定边界
    for tr, te in KFold(5, shuffle=True, random_state=0).split(seeds):
        cv_d[te] = LedoitWolf().fit(X[seeds[tr]]).mahalanobis(X[seeds[te]])
    d = LedoitWolf().fit(X[seeds]).mahalanobis(X)
    thr = np.percentile(cv_d, SEED_PCT)
    changed = 0
    for i, (_, n) in enumerate(kinds):
        if n is not None and d[i] <= thr:
            n.cls, n.sub = "HH", "HH_open"
            changed += 1
    log.info(f"  细分 踩镲/吊镲边界：踩镲样本 {len(seeds)} 个，吊镲类改回开镲 {changed} 个")
    return notes


OPEN_DECAY = 0.8         # 开镲段落：余音比门槛
OPEN_MIN_REL = 0.5       # 参与段落统计的踩镲：起音 ≥ 本曲踩镲中位数的一半（太弱的多为其他镲片串入踩镲轨）
ACCENT_DECAY = 0.9       # 段落外的单个开镲（重音开镲）：余音比门槛
ACCENT_REL = 2.0         # 且起音 ≥ 本曲中位数的 2 倍


def _rms(x, a, b):
    seg = x[max(int(a * SR), 0):max(int(b * SR), 0)]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


def _hh_open(notes, grid, mono):
    """踩镲开 / 闭（spikes/m7_hhopen.py）。余音比 = 起音后 30ms 到下一次镲片类击打之前（最长 180ms）/ 起音，取自踩镲轨。
    单看余音比误报多（test 上标为开镲的仅约 1/3 是真开镲：闭镲也常有长余音），故按演奏习惯分两种：
    - 开镲段落：本小节与前或后一小节合计，可靠踩镲中余音长的 ≥ 2/3 且 ≥ 3 个 → 本小节踩镲全记开镲
      （test2 几乎全曲开镲；test3 第 84~100 小节，用户指出）
    - 段落外：余音很长且明显重击的单个音记开镲（test3 第 61、67、71 小节，用户指出）
    踩镲细类正确率：test2 8%→92%，test 94%→99%，MDB 91%→91%（找回约 1/4 开镲，不增加总错误）。"""
    spb = grid.slots_per_bar
    cym_slots = sorted({n.slot for n in notes if n.cls in ("HH", "CY")})
    nxt = dict(zip(cym_slots, cym_slots[1:]))
    hh = [n for n in notes if n.cls == "HH"]       # 含边界判别改回的开镲：参与段落统计
    if not hh:
        return set()
    rows = []
    for n in hh:
        t = grid.slot_time(n.slot)
        t_next = grid.slot_time(nxt[n.slot]) if n.slot in nxt else t + 1
        att = _rms(mono["hh"], t - 0.005, t + 0.03) + 1e-9
        end = min(t + 0.18, t_next - 0.01)
        dec = _rms(mono["hh"], t + 0.03, end) / att if end - (t + 0.03) >= 0.03 else None
        rows.append((n, dec, att))
    med = float(np.median([a for _, _, a in rows]))
    stat = {}                                       # 小节 → (余音长的可靠音符数, 可靠音符数)
    for n, dec, att in rows:
        if dec is not None and att >= OPEN_MIN_REL * med:
            o, k = stat.get(n.slot // spb, (0, 0))
            stat[n.slot // spb] = (o + (dec >= OPEN_DECAY), k + 1)
    sections = set()
    for b, (o, k) in stat.items():
        for nb in (b - 1, b + 1):
            o2, k2 = stat.get(nb, (0, 0))
            if o + o2 >= 3 and 3 * (o + o2) >= 2 * (k + k2):
                sections.add(b)
    n_sec = n_acc = 0
    for n, dec, att in rows:
        if n.sub == "HH_open":
            continue
        if n.slot // spb in sections:
            n.sub = "HH_open"
            n_sec += 1
        elif dec is not None and dec >= ACCENT_DECAY and att >= ACCENT_REL * med:
            n.sub = "HH_open"
            n_acc += 1
    log.info(f"  细分 踩镲开/闭：开镲段落 {len(sections)} 小节（{n_sec} 个），重音开镲 {n_acc} 个")
    return sections


def _open_section_cymbals(notes, grid, mono, sections):
    """方案 B（演奏角色）：开镲段落中由开镲计时，crash 多在乐句边界（小节第一拍）。段落内（含相邻小节）不在小节第一拍、
    且击点新增能量主要在踩镲轨或新增可忽略的吊镲类音符 → 开镲（同格已有踩镲时去掉该吊镲音符）。
    真 crash 在这些位置的新增能量都在 ride/crash 轨（test2 4 个），不受影响。
    test2 中此类位置的吊镲类输出 32 个，27 个实为开镲；test3 第 89、90 小节第 6 拍（用户指出应同第 85 小节）。"""
    spb = grid.slots_per_bar
    hh_slots = {n.slot for n in notes if n.cls == "HH"}
    drop, changed = set(), 0
    for n in notes:
        b = n.slot // spb
        if n.cls != "CY" or n.slot % spb == 0 or not {b - 1, b, b + 1} & sections:
            continue
        t = grid.slot_time(n.slot)
        post = {k: _power(mono[k], t + POST[0], t + POST[1]) for k in ("hh", "ride", "crash")}
        inc = {k: max(post[k] - _power(mono[k], t + PRE[0], t + PRE[1]), 0.0) for k in post}
        masked = sum(inc.values()) < 0.05 * sum(post.values())      # 新增可忽略：被前一击余音盖住
        if masked or inc["hh"] >= inc["ride"] + inc["crash"]:
            if n.slot in hh_slots:
                drop.add(id(n))
            else:
                n.cls, n.sub = "HH", "HH_open"
            changed += 1
    if changed:
        log.info(f"  细分 开镲段落中的吊镲类 → 开镲：{changed} 个")
    return [n for n in notes if id(n) not in drop]


TOM_FFT = 8192
TOM_FREQS = np.fft.rfftfreq(TOM_FFT, 1 / SR)
TOM_BAND = (TOM_FREQS > 50) & (TOM_FREQS < 400)
TOM_MIN_GAP = 2.0        # 相邻两组音高中心至少差 2 个半音
TOM_MIN_SHARE = 0.05     # 每组至少占本曲嗵鼓音符的 5%
FLOOR_HZ = 97.0          # 组中心低于此频率 → 落地嗵（真实录音落地嗵多在 71~92Hz，中嗵 89~170Hz）


def _tom_f0(toms, t, t_next):
    """嗵鼓轨音高：击点起到下一次嗵鼓击打前（最长 150ms）的频谱中，50~400Hz 内最低的显著峰（≥ 最高峰的 30%）。
    取最高峰时常抓到鼓皮第二振动模式（约基频 1.6 倍）：test2 落地嗵估计值散布在 86~156Hz。"""
    end = min(t + 0.15, t_next - 0.005)
    seg = toms[max(int((t - 0.005) * SR), 0):int(end * SR)]
    if len(seg) < 512:
        return None
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), TOM_FFT))[TOM_BAND]
    peaks = np.where((spec[1:-1] >= spec[:-2]) & (spec[1:-1] >= spec[2:]) & (spec[1:-1] >= 0.3 * spec.max()))[0] + 1
    return float(TOM_FREQS[TOM_BAND][peaks[0] if len(peaks) else np.argmax(spec)])


def _tom_groups(semis):
    """曲内音高（半音）一维分组：排序后穷举分割点，取组内平方误差最小的分法（k = 3、2）；依次检查相邻组中心
    （中位数）差 ≥ TOM_MIN_GAP、每组 ≥ TOM_MIN_SHARE，取第一个满足的，否则 1 组。返回组号（0 = 最高）与组中心。
    初版用百分位初始化的 k-means：落地嗵占一半以上时前两个初始中心都落在落地嗵里，收敛成"落地嗵拆两组 + 中高嗵合一组"，
    再因间隔不足退回 2 组（test3，用户指出高嗵未区分）。"""
    x = np.sort(np.array(semis))
    n = len(x)
    c1, c2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x ** 2)])
    sse = lambda a, b: c2[b] - c2[a] - (c1[b] - c1[a]) ** 2 / (b - a)       # x[a:b] 的组内平方误差
    order = np.argsort(np.argsort(-np.array(semis), kind="stable"), kind="stable")  # 原顺序 → 降序名次
    for k in (3, 2):
        if n < 2 * k:
            continue
        best = None
        if k == 3:
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    v = sse(0, i) + sse(i, j) + sse(j, n)
                    if best is None or v < best[0]:
                        best = (v, (0, i, j, n))
        else:
            for i in range(1, n):
                v = sse(0, i) + sse(i, n)
                if best is None or v < best[0]:
                    best = (v, (0, i, n))
        cuts = best[1]
        groups = [x[a:b] for a, b in zip(cuts[:-1], cuts[1:])]               # 升序：低 → 高
        centers = [float(np.median(g)) for g in groups]
        if np.all(np.diff(centers) >= TOM_MIN_GAP) and all(len(g) >= TOM_MIN_SHARE * n for g in groups):
            # 组号 0 = 最高：按降序名次落在哪一段
            bounds = np.cumsum([len(g) for g in groups[::-1]])
            lab = [int(np.searchsorted(bounds, r, side="right")) for r in order]
            return lab, centers[::-1]
    return [0] * n, [float(np.median(x))]


def _tom_pitch(notes, grid, toms):
    """嗵鼓高 / 中 / 落地（spikes/m7_toms.py）：每套鼓调音不同，按曲内相对音高分组，再用绝对音高辅助命名：
    3 组 → 高 / 中 / 落地；2 组 → 低组像落地嗵时为 中 / 落地，否则 高 / 中；1 组 → 落地或中。
    细类正确率（此前一律记中嗵）：test2 0 → 89%，MDB 8/44 → 21/44，test 4/28 → 8/28（落地与中嗵音高重叠）。"""
    tt = sorted((n for n in notes if n.cls == "TT"), key=lambda n: n.slot)
    rows = []
    for k, n in enumerate(tt):
        t = grid.slot_time(n.slot)
        f = _tom_f0(toms, t, grid.slot_time(tt[k + 1].slot) if k + 1 < len(tt) else t + 1)
        if f is not None:
            rows.append((n, 12 * np.log2(f / 100)))
    if not rows:
        return
    lab, centers = _tom_groups([x for _, x in rows])
    floor = lambda c: 100 * 2 ** (c / 12) < FLOOR_HZ
    if len(centers) == 3:
        names = ("TT_high", "TT_mid", "TT_floor")
    elif len(centers) == 2:
        names = ("TT_mid", "TT_floor") if floor(centers[1]) else ("TT_high", "TT_mid")
    else:
        names = ("TT_floor",) if floor(centers[0]) else ("TT_mid",)
    for (n, _), g in zip(rows, lab):
        n.sub = names[g]
    hz = "、".join(f"{100 * 2 ** (c / 12):.0f}Hz" for c in centers)
    log.info(f"  细分 嗵鼓：{len(centers)} 组（{hz}）→ " + "/".join(f"{nm} {sum(g == j for g in lab)}" for j, nm in enumerate(names)))


def load_or_separate(drums_path, cache_path, device, reuse: bool) -> dict:
    """DrumSep 6 轨：reuse 且有缓存时直接读缓存（float16，约为鼓轨大小的 3 倍），否则分离并写缓存。"""
    if reuse and cache_path.exists():
        log.info(f"  复用 DrumSep 缓存：{cache_path}")
        return dict(zip(STEMS, np.load(cache_path)))
    import torch
    from .audio import load_audio
    from .drumsep import load_drumsep, separate
    model = load_drumsep(device)
    out = separate(model, load_audio(drums_path, SR, 2), device)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    np.save(cache_path, np.stack([out[s] for s in STEMS]).astype(np.float16))
    return out
