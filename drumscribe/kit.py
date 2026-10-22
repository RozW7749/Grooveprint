"""鼓件定义：转写模型输出的五个大类，镲片/嗵鼓的细分类别，以及与 GM 音符号的对应。

大类（family）由 ADTOF 给出；细分类别（sub）由后续的细分步骤给出（DrumSep 旁路，开发中），
未细分时取默认值。写 MIDI 用细分类别的 GM 音符号：MuseScore 会把脚踩踩镲（44）记在谱表下方，
开镲（46）加 "o"，ride（51）、crash（49）用各自的符号。
"""
FAMILIES = ("BD", "SD", "TT", "HH", "CY")

SUBCLASSES = {
    "BD": {"BD": 36},
    "SD": {"SD": 38, "SD_ghost": 38, "SD_rim": 37},                                   # 军鼓、边击
    "TT": {"TT_high": 48, "TT_mid": 47, "TT_floor": 43},              # 高嗵、中嗵、落地嗵
    "HH": {"HH_closed": 42, "HH_pedal": 44, "HH_open": 46},           # 闭镲击打、脚踩合镲、开镲
    "CY": {"CY_crash": 49, "CY_ride": 51, "CY_bell": 53},             # 吊镲、叮叮镲、叮叮镲镲帽
}
DEFAULT_SUB = {"BD": "BD", "SD": "SD", "TT": "TT_mid", "HH": "HH_closed", "CY": "CY_crash"}
GM = {sub: note for subs in SUBCLASSES.values() for sub, note in subs.items()}
FAMILY_OF = {sub: fam for fam, subs in SUBCLASSES.items() for sub in subs}

# 参考谱 MIDI 中的 GM 音符号 → 细分类别（几种 GM 音色并入最接近的类别：中国镲、溅镲并入 crash 等）
GM_TO_SUB = {
    35: "BD", 36: "BD",
    37: "SD_rim", 38: "SD", 40: "SD",
    41: "TT_floor", 43: "TT_floor", 45: "TT_mid", 47: "TT_mid", 48: "TT_high", 50: "TT_high",
    42: "HH_closed", 44: "HH_pedal", 46: "HH_open",
    49: "CY_crash", 52: "CY_crash", 55: "CY_crash", 57: "CY_crash",
    51: "CY_ride", 59: "CY_ride", 53: "CY_bell",
    # Roland 电子鼓扩展编号（Groove MIDI Dataset）：22 闭镲镲边、26 开镲镲边、58 落地嗵鼓边
    22: "HH_closed", 26: "HH_open", 58: "TT_floor",
}
GM_TO_FAMILY = {note: FAMILY_OF[sub] for note, sub in GM_TO_SUB.items()}


def gm_note(family: str, sub: str | None) -> int:
    return GM[sub] if sub else GM[DEFAULT_SUB[family]]
