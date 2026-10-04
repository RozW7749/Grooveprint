"""后处理：按鼓手常识清理转写结果，自动输出最优判断。

每条规则可单独开关，效果在 test 参考谱上逐条量化过（见 log.md）。规则只依赖"网格上的音符 + 模型激活"，
与具体转写模型无关；kick_bleed 针对 ADTOF 的已知毛病，换模型时应重新评估是否需要。
"""
import logging
from collections import defaultdict
from dataclasses import dataclass

from .grid import Grid
from .score import SLOTS_PER_BEAT, Note, slots_per_bar
from .transcribe import THRESHOLD, DrumHits

log = logging.getLogger(__name__)

HANDS = ("SD", "TT", "HH", "CY")          # 需要用手演奏的鼓件（BD 用脚）
HAND_PRIORITY = {"SD": 3, "CY": 2, "HH": 1, "TT": 0}   # 置信度相近时的保留优先级


@dataclass
class Context:
    hits: DrumHits
    grid: Grid

    @property
    def spb(self) -> int:
        return slots_per_bar(self.grid)

    def slot_time(self, slot: int) -> float:
        return self.grid.bar_start + slot * self.grid.beat / SLOTS_PER_BEAT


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


def two_hands(notes, ctx):
    """同一格最多两个手部音符：多出的按置信度从低到高删除（置信度相近时按 SD > CY > HH > TT 保留）。"""
    drop = set()
    for s in _by_slot(notes).values():
        hands = [s[c] for c in HANDS if c in s]
        if len(hands) > 2:
            hands.sort(key=lambda n: (round(n.strength, 1), HAND_PRIORITY[n.cls]), reverse=True)
            drop.update(id(n) for n in hands[2:])
    return [n for n in notes if id(n) not in drop]


# ---------- 节奏型一致性：以前后各 2 小节的同一位置为参照 ----------
SPAN = 2


def _neighbor_votes(present, bars_with_notes, bar, pos, cls, spb):
    """前后 SPAN 小节（只算有音符的小节）中，同一位置同一鼓件出现的次数，以及参与比较的小节数。"""
    nbs = [bar + d for d in range(-SPAN, SPAN + 1) if d and (bar + d) in bars_with_notes]
    return sum(((nb * spb + pos), cls) in present for nb in nbs), len(nbs)


def pattern_fill(notes, ctx, classes=("CY",), ratio=0.5, need=3):
    """补音：某格激活略低于门槛（≥ 门槛 × ratio），但前后小节同一位置多数都有该鼓件 → 补上。

    test 上漏掉的 ride 激活中位 0.25（门槛 0.30），而真正空的格 95% 低于 0.09，区分明显：补回 20、误报 1。
    踩镲不补：两种分布重叠多，test 上补回 12 却多出 30 个误报。
    """
    spb = ctx.spb
    present = {(n.slot, n.cls) for n in notes}
    bars = {n.slot // spb for n in notes}
    added = []
    for bar in bars:
        for pos in range(spb):
            slot = bar * spb + pos
            for cls in classes:
                if (slot, cls) in present:
                    continue
                votes, total = _neighbor_votes(present, bars, bar, pos, cls, spb)
                if total >= need and votes >= need:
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


RULE_FUNCS = {"kick_bleed": kick_bleed, "cymbal_conflict": cymbal_conflict, "two_hands": two_hands,
              "pattern_fill": pattern_fill, "pattern_prune": pattern_prune}
# 默认启用的规则及执行顺序：先清冲突，再按节奏型补音/删音，最后做可演奏性兜底（补进来的音也要受两只手的约束）
# kick_bleed 默认停用，原因见其说明
RULES = ["cymbal_conflict", "pattern_fill", "pattern_prune", "two_hands"]
