"""鼓件分离（M7，DrumSep 旁路）：把 Demucs 分出的鼓轨再拆成 6 轨，供镲片/嗵鼓细分使用。

模型：MDX23C DrumSep（aufr33 & jarredou），输出 kick / snare / toms / hh / ride / crash。
是候选中唯一能把踩镲、ride、crash 分开的（inagoy DrumSep 镲片合一；LarsNet 与 jarredou 5 轨 ride+crash 合一）。
原发布仓库 jarredou/models 已删除，权重取自 HuggingFace 镜像 Politrees/UVR_resources；
同系列模型标注 CC BY-NC-SA 4.0（非商用）。以 weights_only 安全加载。
模型结构代码见 vendor/mdx23c.py（MIT）。

旁路设计（见 log.md）：不改动转写主路（ADTOF 仍用"混音 + 3×鼓轨"），分离结果只用于给已有击点贴细分标签。
"""
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from .vendor.mdx23c import TFC_TDF_net

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1] / "third_party" / "drumsep"
CKPT = ROOT / "MDX23C-DrumSep-aufr33-jarredou.ckpt"
CONFIG = ROOT / "config_drumsep_mdx23c.yaml"
STEMS = ("kick", "snare", "toms", "hh", "ride", "crash")


def _namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in d.items()})
    return d


def _load_config():
    """配置里有 !!python/tuple 标签（训练增强参数，推理用不到），safe_load 不认识，注册为列表即可。"""
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda ld, node: ld.construct_sequence(node))
    return _namespace(yaml.load(CONFIG.read_text(encoding="utf-8"), Loader=Loader))


def load_drumsep(device: str):
    config = _load_config()
    model = TFC_TDF_net(config)
    state = torch.load(CKPT, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    instruments = list(config.training.instruments)
    assert tuple(instruments) == STEMS, f"模型输出音轨与预期不符：{instruments}"
    return model.eval().to(device), config


def separate(model_and_config, drums: np.ndarray, device: str) -> dict:
    """drums：(2, 采样点数) 的 44.1kHz 鼓轨。返回 {音轨名: (2, 采样点数)}。"""
    model, config = model_and_config
    out = overlap_add(model, config, drums, device, len(STEMS))
    return {name: out[i] for i, name in enumerate(STEMS)}


def overlap_add(model, config, audio: np.ndarray, device: str, n_out: int) -> np.ndarray:
    """MSST 系模型的分块推理：块长取配置的 chunk_size，相邻块重叠 (num_overlap-1)/num_overlap，
    块首尾各 1/10 线性渐入渐出后叠加，再除以权重和，避免接缝。模型输出 (1, 音轨, 2, 块长)。"""
    chunk = int(config.audio.chunk_size)
    step = chunk // int(config.inference.num_overlap)
    fade = chunk // 10
    window = torch.ones(chunk)
    window[:fade] = torch.linspace(0, 1, fade)
    window[-fade:] = torch.linspace(1, 0, fade)

    mix = torch.from_numpy(audio.astype(np.float32))
    n = mix.shape[1]
    border = chunk - step
    padded = torch.nn.functional.pad(mix, (border, border + chunk), mode="constant")
    out = torch.zeros(n_out, 2, padded.shape[1])
    weight = torch.zeros(padded.shape[1])
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device == "cuda"):
        for start in range(0, padded.shape[1] - chunk + 1, step):
            seg = padded[:, start:start + chunk].unsqueeze(0).to(device)
            pred = model(seg)[0].float().cpu()            # (音轨, 2, chunk)
            out[..., start:start + chunk] += pred * window
            weight[start:start + chunk] += window
    out = out / weight.clamp(min=1e-6)
    return out[..., border:border + n].numpy()
