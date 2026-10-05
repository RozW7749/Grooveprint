"""细分（M7）：用 DrumSep 6 轨给已识别的音符贴细分类别。大类仍以 ADTOF 为准（旁路设计）。

已启用：
- 吊镲类 ride / crash：比较击点附近 ride 轨与 crash 轨的能量（spikes/m7_drumsep.py：合成 83%、MDB 80%、test 87%，
  接入前全记为 crash，14~20%）。不用 DrumSep 判"踩镲还是吊镲"：ride 的声音大量漏进踩镲轨（ride 击点处踩镲轨能量
  占比 0.22，ride 轨仅 0.06），镲帽几乎全在踩镲轨。
待开发：踩镲开/闭/脚踩、嗵鼓高/中/落地（见 log.md）。
"""
import logging

import numpy as np

from .drumsep import STEMS
from .grid import Grid
from .score import Note

log = logging.getLogger(__name__)

SR = 44100
WINDOW = (-0.02, 0.06)          # 击点附近的能量窗口（秒）：量化后的格点时间与真实击点相差多在 ±15ms 内


def _energy(sig, t):
    i, j = int((t + WINDOW[0]) * SR), int((t + WINDOW[1]) * SR)
    seg = sig[max(i, 0):max(j, 0)]
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


def subdivide(notes: list[Note], grid: Grid, stems: dict, no_ride: bool = False) -> list[Note]:
    """no_ride：用户确认本曲没有 ride 时，判为 ride 的计时镲片一律改记为开镲（踩镲大类）。
    test2 的半开踩镲计时，ADTOF、DrumSep 踩镲轨能量比、高频平坦度都把它当成吊镲类（音色接近 ride），
    仅凭音频无法可靠区分，故交给用户这一首歌级的判断。"""
    mono = {k: (v.mean(0) if v.ndim == 2 else v).astype(np.float32) for k, v in stems.items()}
    cy = [n for n in notes if n.cls == "CY"]
    margin = {}                                   # log(ride 能量 / crash 能量)：>0 偏 ride
    for n in cy:
        t = grid.slot_time(n.slot)
        margin[id(n)] = float(np.log((_energy(mono["ride"], t) + 1e-9) / (_energy(mono["crash"], t) + 1e-9)))
        n.sub = "CY_ride" if margin[id(n)] > 0 else "CY_crash"
    _ride_crash_context(cy, margin, grid.slots_per_bar)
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


def _ride_crash_context(cy, margin, spb):
    """按演奏习惯修正 ride / crash（用户反馈 test3re2：第 37~60 小节整段 ride 计时多被能量判为 crash，
    第 2、18 小节的 crash 被判为 ride）：
    - 密集（计时）：前后 1 小节内平均每小节 ≥ DENSE_PER_BAR 个 → ride；
      但小节第一拍上明显像 crash 的保留 crash（计时段开头的重音）
    - 稀疏：落在小节第一拍、或明显像 crash → crash；其余按能量
    注意：用 crash 计时的打法（摇滚副歌常见）会被判为 ride，需在测试套件上衡量得失。
    """
    slots = np.array([n.slot for n in cy])
    for n in cy:
        near = np.sum(np.abs(slots - n.slot) <= spb)              # 含自身，跨约 3 小节
        dense = near / 3 >= DENSE_PER_BAR
        downbeat = n.slot % spb == 0
        strong_crash = margin[id(n)] < -STRONG_CRASH
        if dense:
            n.sub = "CY_crash" if downbeat and strong_crash else "CY_ride"
        elif downbeat or strong_crash:
            n.sub = "CY_crash"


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
