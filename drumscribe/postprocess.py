"""后处理：按鼓手常识清理转写结果，自动输出最优判断。

每条规则可单独开关，效果在 test 参考谱上逐条量化过（见 log.md）。规则只依赖"网格上的音符 + 模型激活"，
与具体转写模型无关；kick_bleed 针对 ADTOF 的已知毛病，换模型时应重新评估是否需要。
"""
import logging
from collections import defaultdict
from dataclasses import dataclass

from .grid import SLOTS_PER_16TH, Grid
from .score import Note
from .transcribe import THRESHOLD, DrumHits

log = logging.getLogger(__name__)

HANDS = ("SD", "TT", "HH", "CY")          # 需要用手演奏的鼓件（BD 用脚）
HAND_PRIORITY = {"SD": 3, "CY": 2, "HH": 1, "TT": 0}   # 置信度相近时的保留优先级
# 同一下击打常被同时判成的两类（音色相近）；同格出现时只可能是其中一个
CONFUSABLE = {"HH": "CY", "CY": "HH", "SD": "TT", "TT": "SD"}


@dataclass
class Context:
    hits: DrumHits
    grid: Grid

    @property
    def spb(self) -> int:
        return self.grid.slots_per_bar

    def slot_time(self, slot: int) -> float:
        return self.grid.slot_time(slot)


def postprocess(notes: list[Note], hits: DrumHits, grid: Grid, rules=None) -> list[Note]:
    ctx = Context(hits, grid)
    for name in (RULES if rules is None else rules):
        before = len(notes)
        notes = RULE_FUNCS[name](notes, ctx)
        log.info(f"  后处理 {name}：{len(notes) - before:+d} 个音符")
    return sorted(notes, key=lambda n: (n.slot, n.cls))


def _by_slot(notes):
    slots = defaultdict(dict)
    for n in notes:
        slots[n.slot][n.cls] = n
    return slots


def kick_bleed(notes, ctx):
    """底鼓与嗵鼓同格时删掉嗵鼓：底鼓的低频尾音常被 ADTOF 误判为落地嗵。

    【默认停用】test 上与底鼓同格的嗵鼓 36 个仅 3 个真实（-21 多音），但 test2 有"底鼓+落地嗵齐奏"段落，
    会误删约 115 个很可能真实的嗵鼓。真假两组的置信度、同小节嗵鼓密度都分不开，暂无可靠判据。
    """
    drop = {id(s["TT"]) for s in _by_slot(notes).values()
            if "TT" in s and "BD" in s and s["TT"].strength < s["BD"].strength + 0.1}
    return [n for n in notes if id(n) not in drop]


def cymbal_conflict(notes, ctx):
    """踩镲与吊镲同格时只保留一个：置信度差距明显（≥0.1）时留高的；相近时选与前后一小节内计时镲片一致的那个。

    对应"踩镲重击被同时判为 HH + CY"（缺陷 2）；test 上 22 处同格全是重复判定。
    只看上下文会被带偏：ride 段落里模型本就常把 ride 判成踩镲（test 上上下文选对 15/22，置信度选对 19/22）。
    """
    slots = _by_slot(notes)
    single = {"HH": [], "CY": []}
    for slot, s in slots.items():
        if ("HH" in s) != ("CY" in s):
            single["HH" if "HH" in s else "CY"].append(slot)
    drop = set()
    for slot, s in slots.items():
        if "HH" in s and "CY" in s:
            diff = s["HH"].strength - s["CY"].strength
            near = {c: sum(abs(x - slot) <= ctx.spb for x in xs) for c, xs in single.items()}
            if abs(diff) < 0.1 and near["HH"] != near["CY"]:
                keep = "HH" if near["HH"] > near["CY"] else "CY"
            else:
                keep = "HH" if diff >= 0 else "CY"
            drop.add(id(s["CY" if keep == "HH" else "HH"]))
    return [n for n in notes if id(n) not in drop]


def drum_conflict(notes, ctx):
    """军鼓与嗵鼓同格时，只在一方明显是"孤立误判"时删掉它，否则两者都保留（双手齐奏完全可演奏）。

    孤立：该鼓件在本小节只出现这一次、且相似小节同位置从未出现；同时另一方在相似小节同位置出现 ≥2 次。
    针对 test2 第 75、78 小节"嗵鼓节奏型中冒出一个军鼓"。
    初版一律二选一（留军鼓）过严：误删了 test2 第 122、123 小节真实的军鼓+嗵鼓齐奏（用户指出）。
    代价：test 中军鼓格的假嗵鼓（31 个）大多成组出现、不满足"孤立"，会保留下来。
    """
    spb = ctx.spb
    present = {(n.slot, n.cls) for n in notes}
    bars = {n.slot // spb for n in notes}
    per_bar = defaultdict(int)
    for n in notes:
        per_bar[(n.slot // spb, n.cls)] += 1
    drop = set()
    for slot, s in _by_slot(notes).items():
        if "SD" in s and "TT" in s:
            bar, pos = slot // spb, slot % spb
            votes = {c: _neighbor_votes(present, bars, bar, pos, c, spb)[0] for c in ("SD", "TT")}
            isolated = [c for c, other in (("SD", "TT"), ("TT", "SD"))
                        if per_bar[(bar, c)] == 1 and votes[c] == 0 and votes[other] >= 2]
            if len(isolated) == 1:
                drop.add(id(s[isolated[0]]))
    return [n for n in notes if id(n) not in drop]


HH_STICKING_MIN_BPM = 100


def hh_sticking(notes, ctx):
    """双手 16 分踩镲时，军鼓格不放踩镲：演奏可行性优先于听感。

    踩镲占用 e、a 位置（≥3 处）说明是双手交替；此时打军鼓的那只手离开了踩镲，该格踩镲空出。
    速度低于 HH_STICKING_MIN_BPM 时单手 16 分也常见，不处理；8 分踩镲（单手）小节不受影响。
    test 参考谱：双手 16 分小节的军鼓格 108 处全无踩镲；转写在这些位置的踩镲置信度（中位 0.61）
    与其他位置（0.62）无差别，无法靠置信度区分，只能按演奏法判断。
    """
    if ctx.grid.bpm < HH_STICKING_MIN_BPM:
        return notes
    spb = ctx.spb
    hh_ea = defaultdict(int)                      # 小节 → 踩镲占用 e/a 位置的数量
    for n in notes:
        if n.cls == "HH" and n.slot % (2 * SLOTS_PER_16TH) == SLOTS_PER_16TH:      # 16 分的 e / a 位置
            hh_ea[n.slot // spb] += 1
    drop = set()
    for s in _by_slot(notes).values():
        if "HH" in s and "SD" in s and hh_ea[s["HH"].slot // spb] >= 3:
            drop.add(id(s["HH"]))
    return [n for n in notes if id(n) not in drop]


def two_hands(notes, ctx):
    """同一格最多两个手部音符：多出的按置信度从低到高删除（置信度相近时按 SD > CY > HH > TT 保留）。"""
    drop = set()
    for s in _by_slot(notes).values():
        hands = [s[c] for c in HANDS if c in s]
        if len(hands) > 2:
            hands.sort(key=lambda n: (round(n.strength, 1), HAND_PRIORITY[n.cls]), reverse=True)
            drop.update(id(n) for n in hands[2:])
    return [n for n in notes if id(n) not in drop]


# ---------- 节奏型一致性：以前后各 2 小节中"打法相似"的小节同一位置为参照 ----------
SPAN = 2
MIN_SIMILARITY = 0.5   # 两小节音符集合的 Jaccard 相似度；低于此值（如加花小节）不参与投票


def _bar_content(present, bar, spb):
    return {(s % spb, c) for s, c in present if s // spb == bar}


def _neighbor_votes(present, bars_with_notes, bar, pos, cls, spb):
    """前后 SPAN 个相似小节中，同一位置同一鼓件出现的次数，以及参与比较的小节数。

    只用相似小节：test2 第 78 小节曾因后面的加花小节恰好在同位置有军鼓而判错。
    """
    mine = _bar_content(present, bar, spb) - {(pos, cls)}
    votes = total = 0
    for d in range(-SPAN, SPAN + 1):
        nb = bar + d
        if not d or nb not in bars_with_notes:
            continue
        other = _bar_content(present, nb, spb) - {(pos, cls)}
        if len(mine & other) / max(1, len(mine | other)) < MIN_SIMILARITY:
            continue
        total += 1
        votes += ((nb * spb + pos), cls) in present
    return votes, total


def pattern_fill(notes, ctx, classes=("CY",), ratio=0.5, need=2):
    """补音：某格激活略低于门槛（≥ 门槛 × ratio），但前后相似小节同一位置多数都有该鼓件 → 补上。

    test 上漏掉的 ride 激活中位 0.25（门槛 0.30），而真正空的格 95% 低于 0.09，区分明显：补回 20、误报 1。
    踩镲不补：两种分布重叠多，test 上补回 12 却多出 30 个误报。
    票数：≥ need 且不少于参与比较小节数的一半。初版要求 ≥3 票过严：test3 第 39、47、50 等小节第 4 拍
    军鼓下的 ride 多处漏掉，相邻小节自己也常漏，凑不够 3 票（用户精听指出）；放宽后 test 再补回 23、误报 +2。
    范围试过扩到全曲相似小节，不如前后 2 小节（spikes 见 log.md）。
    """
    spb = ctx.spb
    present = {(n.slot, n.cls) for n in notes}
    bars = {n.slot // spb for n in notes}
    added = []
    for bar in bars:
        for pos in range(spb):
            slot = bar * spb + pos
            for cls in classes:
                # 已有本类或易混的另一类时不补：否则会重新制造刚被清掉的冲突（test2 第 66、67、112 小节踩过）
                if (slot, cls) in present or (slot, CONFUSABLE[cls]) in present:
                    continue
                votes, total = _neighbor_votes(present, bars, bar, pos, cls, spb)
                if votes >= need and 2 * votes >= total:
                    a = ctx.hits.activation_near(cls, ctx.slot_time(slot))
                    if a >= ratio * THRESHOLD[cls]:
                        added.append(Note(slot, cls, a))
    return notes + added


def pattern_prune(notes, ctx, margin=0.1):
    """删孤立弱音：置信度刚过门槛（< 门槛 + margin），且前后小节同一位置都没有该鼓件 → 删除。

    对应"稳定节奏型中突然出现、与听感不符的音符"。只动弱音，避免误删真实的加花。
    """
    spb = ctx.spb
    present = {(n.slot, n.cls) for n in notes}
    bars = {n.slot // spb for n in notes}
    keep = []
    for n in notes:
        if n.strength < THRESHOLD[n.cls] + margin:
            votes, total = _neighbor_votes(present, bars, n.slot // spb, n.slot % spb, n.cls, spb)
            if total >= 3 and votes == 0:
                continue
        keep.append(n)
    return keep


RULE_FUNCS = {"kick_bleed": kick_bleed, "cymbal_conflict": cymbal_conflict, "drum_conflict": drum_conflict,
              "pattern_fill": pattern_fill, "pattern_prune": pattern_prune, "hh_sticking": hh_sticking,
              "two_hands": two_hands}
# 默认启用的规则及执行顺序：先清同格冲突，再按节奏型补音/删音，最后做演奏法与可演奏性兜底
# kick_bleed 默认停用，原因见其说明
RULES = ["cymbal_conflict", "drum_conflict", "pattern_fill", "pattern_prune", "hh_sticking", "two_hands"]
