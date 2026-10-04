"""鼓分轨（M1）：用 Demucs htdemucs 从混音中分离出鼓。"""
import logging
import os
from pathlib import Path

# 模型已缓存时离线加载：不再每次联网检查（网络不稳时也能跑，也不会出现 HF_TOKEN 提示）。
# 必须在导入 demucs（及其依赖的 huggingface_hub）之前设置。
_HF_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / "models--adefossez--HTDemucs"
if _HF_CACHE.exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch  # noqa: E402
from demucs.apply import apply_model  # noqa: E402
from demucs.pretrained import get_model  # noqa: E402

log = logging.getLogger(__name__)

MODEL_NAME = "htdemucs"


def load_separator():
    model = get_model(MODEL_NAME)
    model.eval()
    return model


def separate_drums(model, mix: np.ndarray, device: str) -> np.ndarray:
    """输入混音 (声道数, 采样点数)，返回同形状的鼓轨。

    split=True 会把长音频切成小段逐段推理，4GB 显存够用；
    显存仍然不够时自动退回 CPU（慢，但能跑完）。
    """
    wav = torch.from_numpy(mix)
    # 与 Demucs 官方命令行一致：按整体均值/标准差归一化，推理后再还原
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std

    try:
        sources = _run(model, wav, device)
    except torch.cuda.OutOfMemoryError:
        log.warning("显存不足，改用 CPU 分轨（会慢很多）")
        torch.cuda.empty_cache()
        sources = _run(model, wav, "cpu")

    drums = sources[model.sources.index("drums")] * std + mean
    return drums.numpy()


def _run(model, wav: torch.Tensor, device: str) -> torch.Tensor:
    with torch.no_grad():
        out = apply_model(model, wav[None], device=device, split=True,
                          overlap=0.25, shifts=0, progress=True)
    return out[0].cpu()
