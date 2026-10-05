"""鼓转写（M2）：ADTOF 模型，输入为"原混音 + 3×鼓轨"。

为什么是 3x：只用原混音，ride 几乎全被认成踩镲；只用鼓轨，分轨会损伤镲片导致漏音。
二者叠加兼顾两头（test 上 F 值 0.76/0.81 → 0.89，test2 人工比对稳健性最好），
倍数在 2~4 之间结果几乎不变。详见 log.md。
"""
from dataclasses import dataclass

import numpy as np
import torch
from adtof_pytorch import (FRAME_RNN_THRESHOLDS, PeakPicker, calculate_n_bins,
                           create_frame_rnn_model, get_default_weights_path)
from adtof_pytorch.audio import create_adtof_processor

from .kit import FAMILIES

SAMPLERATE = 44100            # ADTOF 训练时的采样率
FPS = 100                     # 模型每秒输出帧数
STEM_GAIN = 3.0
CLASSES = FAMILIES             # ADTOF 输出顺序与 kit.FAMILIES 一致；CY 含 crash 与 ride，HH 含开/闭/脚踩


THRESHOLD = dict(zip(CLASSES, FRAME_RNN_THRESHOLDS))   # 各类的判定门槛


@dataclass
class DrumHits:
    times: dict      # 类别 → 击点时间数组（秒）
    strength: dict   # 类别 → 击点处的模型置信度数组（0~1，写 MIDI 时用作力度）
    act: np.ndarray  # 模型逐帧激活（帧数 × 类别数，FPS 帧/秒），后处理补音时查亚阈值反应

    def activation_near(self, cls: str, t: float, window: float = 0.03) -> float:
        """t 秒附近 ±window 内该类的最大激活。"""
        i = CLASSES.index(cls)
        lo, hi = int(round((t - window) * FPS)), int(round((t + window) * FPS)) + 1
        seg = self.act[max(0, lo):max(0, hi), i]
        return float(seg.max()) if len(seg) else 0.0


def build_input(mix: np.ndarray, drums: np.ndarray) -> np.ndarray:
    """单声道混音与鼓轨（同采样率、已对齐）→ 转写输入。峰值归一化到 1/1.05。"""
    n = min(len(mix), len(drums))
    sig = mix[:n] + STEM_GAIN * drums[:n]
    return (sig / (np.abs(sig).max() * 1.05 + 1e-9)).astype(np.float32)


def load_transcriber(device: str):
    model = create_frame_rnn_model(calculate_n_bins())
    ckpt = torch.load(get_default_weights_path(), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt.get("model_weights", ckpt), strict=True)
    return model.eval().to(device)


def transcribe(model, audio: np.ndarray, device: str) -> DrumHits:
    """audio：44.1kHz 单声道。返回各鼓件的击点时间与置信度。"""
    proc = create_adtof_processor(sample_rate=SAMPLERATE, fps=FPS)
    spec = proc.apply_filterbank(proc.compute_stft(audio)).T[:, :, None]
    with torch.no_grad():
        act = model(torch.from_numpy(spec).float()[None].to(device))[0].cpu().numpy()

    picked = PeakPicker(thresholds=FRAME_RNN_THRESHOLDS, fps=FPS).pick(act, labels=range(len(CLASSES)))[0]
    times, strength = {}, {}
    for i, name in enumerate(CLASSES):
        t = np.array(picked[i])
        frames = np.clip(np.round(t * FPS).astype(int), 0, len(act) - 1)
        times[name] = t
        strength[name] = act[frames, i] if len(t) else np.array([])
    return DrumHits(times, strength, act)
