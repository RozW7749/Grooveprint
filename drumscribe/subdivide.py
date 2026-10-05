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


def subdivide(notes: list[Note], grid: Grid, stems: dict) -> list[Note]:
    mono = {k: (v.mean(0) if v.ndim == 2 else v).astype(np.float32) for k, v in stems.items()}
    counts = {"CY_ride": 0, "CY_crash": 0}
    for n in notes:
        if n.cls == "CY":
            t = grid.slot_time(n.slot)
            n.sub = "CY_ride" if _energy(mono["ride"], t) > _energy(mono["crash"], t) else "CY_crash"
            counts[n.sub] += 1
    log.info(f"  细分 吊镲类：ride {counts['CY_ride']}，crash {counts['CY_crash']}")
    return notes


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
